"""Offline safeguards for the temporary PM QoS experiment; never launch a benchmark."""

import argparse
import importlib.util
import json
from pathlib import Path
import signal
import tempfile
import unittest
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("latency_probe", ROOT / "scripts/fr3_latency_probe.py")
PROBE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PROBE)


def raw_result(histogram=None, cycles=2000, maximum=10):
    return {"resolution_in_ns": 0, "thread": {"0": {
        "histogram": histogram if histogram is not None else {"10": 2000},
        "cycles": cycles, "max": maximum, "cpu": 6}}}


class ThermalTests(unittest.TestCase):
    def test_only_allowlisted_cpu_temp1_is_read(self):
        paths = [Path(f"/sys/class/hwmon/hwmon{i}") for i in range(5)]
        drivers = dict(zip(paths, ["dell_smm", "dell_ddv", "acpitz", "coretemp", "k10temp"]))
        reads = []

        def read(path):
            reads.append(path)
            if path.name == "name":
                return drivers[path.parent]
            if path.name == "temp1_input" and drivers[path.parent] in {"coretemp", "k10temp"}:
                return "42000"
            self.fail(f"Unapproved temperature or firmware attribute read: {path}")

        def glob(path, pattern):
            self.assertEqual(path, Path("/sys/class/hwmon"))
            self.assertEqual(pattern, "hwmon*")
            return iter(paths)

        with patch.object(PROBE.Path, "glob", autospec=True, side_effect=glob), \
                patch.object(PROBE, "read_text", side_effect=read):
            result = PROBE.thermal_snapshot()
        self.assertEqual(len(result["sensors"]), 2)
        self.assertEqual([item["driver"] for item in result["skipped_drivers"]],
                         ["dell_smm", "dell_ddv", "acpitz"])
        self.assertEqual([path for path in reads if path.name != "name"],
                         [paths[3] / "temp1_input", paths[4] / "temp1_input"])


class HistogramTests(unittest.TestCase):
    def test_normal_result_and_threshold_equality(self):
        result = PROBE.latency_summary(raw_result({"10": 1999, "100": 1}, maximum=100), 2, 6)
        self.assertTrue(result["candidate_pass"])
        self.assertEqual(result["count_exceeding_us"], {"100": 0, "2000": 0})
        self.assertEqual(result["p99_99"]["value_us"], 100)

    def test_overflows_count_for_both_thresholds_and_quantile_is_bounded(self):
        result = PROBE.latency_summary(raw_result({"10": 1996, "101": 1, "2000": 1},
                                                  maximum=12000), 2, 6)
        self.assertEqual(result["overflow_cycles"], 2)
        self.assertEqual(result["count_exceeding_us"], {"100": 4, "2000": 2})
        self.assertIsNone(result["p99_99"]["value_us"])
        self.assertEqual(result["p99_99"]["lower_bound_us"], 10000)
        self.assertFalse(result["candidate_pass"])

    def test_missing_histogram_cannot_look_like_good_result(self):
        with self.assertRaises(ValueError):
            PROBE.latency_summary(raw_result({}), 2, 6)

    def test_inconsistent_histogram_and_cpu_rejected(self):
        samples = [raw_result({"10": 2001}), raw_result({"11": 2000}),
                   raw_result({"10": 2000}, maximum=10001), raw_result({"bad": 2000})]
        for sample in samples:
            with self.subTest(sample=sample), self.assertRaises(ValueError):
                PROBE.latency_summary(sample, 2, 6)
        with self.assertRaises(ValueError):
            PROBE.latency_summary(raw_result(), 2, 7)

    def test_short_measurement_is_not_a_candidate_pass(self):
        result = PROBE.latency_summary(raw_result({"10": 10}, cycles=10), 2, 6)
        self.assertFalse(result["candidate_pass"])


class LifecycleTests(unittest.TestCase):
    def test_exclusive_lock_closes_on_busy_and_does_not_start_experiment(self):
        with patch.object(PROBE.os, "open", return_value=43), \
                patch.object(PROBE.fcntl, "flock", side_effect=BlockingIOError), \
                patch.object(PROBE.os, "close") as closed, \
                patch.object(PROBE.os, "write") as written:
            with self.assertRaises(RuntimeError):
                with PROBE.experiment_lock():
                    self.fail("busy lock must prevent experiment")
        closed.assert_called_once_with(43)
        written.assert_not_called()

    def test_monitor_affinity_restored_on_exception(self):
        with patch.object(PROBE.os, "sched_getaffinity", side_effect=[{0, 1, 6}, {0, 1}]), \
                patch.object(PROBE.os, "sched_setaffinity") as affinity:
            with self.assertRaises(RuntimeError):
                with PROBE.monitor_affinity(6) as report:
                    self.assertEqual(report["during_experiment"], [0, 1])
                    raise RuntimeError("mock failure")
        self.assertEqual(affinity.call_args_list[0].args, (0, {0, 1}))
        self.assertEqual(affinity.call_args_list[1].args, (0, {0, 1, 6}))

    def test_qos_released_on_exception(self):
        audit = {}
        with patch.object(PROBE.os, "open", return_value=42) as opened, \
                patch.object(PROBE.os, "write", return_value=4) as written, \
                patch.object(PROBE.os, "close") as closed:
            with self.assertRaises(RuntimeError):
                with PROBE.qos_request(True, audit):
                    closed.assert_not_called()
                    raise RuntimeError("simulated measurement error")
        self.assertEqual(opened.call_args.args[0], "/dev/cpu_dma_latency")
        self.assertEqual(written.call_args.args, (42, b"\0\0\0\0"))
        closed.assert_called_once_with(42)
        self.assertTrue(audit["released"])

    def test_partial_qos_write_releases_descriptor(self):
        audit = {}
        with patch.object(PROBE.os, "open", return_value=42), \
                patch.object(PROBE.os, "write", return_value=2), \
                patch.object(PROBE.os, "close") as closed:
            with self.assertRaises(OSError):
                with PROBE.qos_request(True, audit):
                    self.fail("partial request must fail before measurement")
        closed.assert_called_once_with(42)
        self.assertFalse(audit["acquired"])

    def test_baseline_never_opens_qos(self):
        with patch.object(PROBE.os, "open") as opened:
            with PROBE.qos_request(False, {}):
                pass
        opened.assert_not_called()

    def test_stop_file_prevents_subprocess(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / "STOP").touch()
            args = argparse.Namespace(cpu=6, duration=2, interface=None)
            with patch.object(PROBE, "snapshot", return_value={}), \
                    patch.object(PROBE.subprocess, "Popen") as launch:
                result = PROBE.run_stage(args, directory, "baseline", False, PROBE.StopRequest(directory))
            self.assertEqual(result["status"], "cancelled")
            launch.assert_not_called()

    def test_signal_stops_child_before_releasing_qos(self):
        calls = []
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            stop = PROBE.StopRequest(directory)
            args = argparse.Namespace(cpu=6, duration=2, interface=None)
            process = Mock(pid=1234, returncode=None)
            process.poll.side_effect = lambda: process.returncode

            def launch(command, **_kwargs):
                output = next(item.split("=", 1)[1] for item in command if item.startswith("--json="))
                Path(output).write_text(json.dumps(raw_result()))
                stop.signal(signal.SIGTERM, None)
                return process

            def killed(_pid, _signal):
                calls.append("stop_child")
                process.returncode = 0

            with patch.object(PROBE, "snapshot", return_value={}), \
                    patch.object(PROBE.subprocess, "Popen", side_effect=launch), \
                    patch.object(PROBE.os, "open", return_value=42), \
                    patch.object(PROBE.os, "write", return_value=4), \
                    patch.object(PROBE.os, "close", side_effect=lambda _fd: calls.append("close_qos")), \
                    patch.object(PROBE.os, "killpg", side_effect=killed):
                result = PROBE.run_stage(args, directory, "pm_qos_zero", True, stop)
            self.assertEqual(result["status"], "cancelled")
            self.assertFalse(result["candidate_pass"])
            self.assertEqual(calls, ["stop_child", "close_qos"])
            self.assertTrue(result["pm_qos"]["released"])

    def test_order_is_aba_and_failure_prevents_next_configuration(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            args = argparse.Namespace(cpu=6, duration=2)
            stages = []

            def stage(_args, _directory, name, qos, _stop):
                stages.append((name, qos))
                return {"status": "error" if qos else "completed", "candidate_pass": False,
                        "pm_qos": {"released": True}}

            with patch.object(PROBE, "run_stage", side_effect=stage):
                result = PROBE.run_experiment(args, directory)
            self.assertEqual(stages, [("baseline", False), ("pm_qos_zero", True)])
            self.assertEqual(result["status"], "error")
            self.assertTrue(result["qos_released"])
            self.assertFalse(result["comparison_completed"])

    def test_empty_existing_output_is_allowed_but_evidence_is_protected(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            PROBE.prepare_output(directory)
            (directory / "existing.json").write_text("{}")
            with self.assertRaises(ValueError):
                PROBE.prepare_output(directory)

    def test_default_is_inspection_and_nonroot_run_is_rejected(self):
        with patch.object(PROBE.os, "sched_getaffinity", return_value={0, 6}):
            args = PROBE.parse_args([])
            self.assertFalse(args.run)
            self.assertEqual(args.duration, 600)
            with patch.object(PROBE.os, "geteuid", return_value=1000), \
                    patch.object(PROBE, "run_experiment") as run:
                with self.assertRaises(SystemExit):
                    PROBE.main(["--run"])
                run.assert_not_called()

    def test_command_keeps_limits_and_pins_one_fifo_thread(self):
        args = argparse.Namespace(cpu=6, duration=600)
        with patch.object(PROBE.os, "sched_getaffinity", return_value={0, 6}):
            command = PROBE.cyclictest_command(args, Path("unused"))
        for expected in ("--affinity=6", "--mainaffinity=0", "--threads=1", "--priority=80",
                         "--policy=fifo", "--interval=1000", "--mlockall", "--default-system"):
            self.assertIn(expected, command)
        self.assertNotIn("--latency=0", command)
        self.assertEqual(PROBE.SCHEDULING_LIMIT_US, 100)


if __name__ == "__main__":
    unittest.main()
