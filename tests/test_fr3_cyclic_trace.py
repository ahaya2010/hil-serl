"""Mocked tracefs/process lifecycle; never fork, trace, or run cyclictest."""

from contextlib import ExitStack, nullcontext
import importlib.util
import io
import json
from pathlib import Path
import signal
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/fr3_cyclic_trace.py"
SPEC = importlib.util.spec_from_file_location("cyclic_trace", SCRIPT)
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)


class CyclicTraceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "tracefs"
        self.output = Path(temporary.name) / "output"
        self.output.mkdir()
        values = {
            "current_tracer": "nop", "tracing_on": "1", "tracing_cpumask": "ffffff",
            "osnoise/cpus": "0-23", "osnoise/timerlat_period_us": "1000",
            "osnoise/stop_tracing_us": "0", "osnoise/stop_tracing_total_us": "0",
            "osnoise/print_stack": "0", "events/osnoise/enable": "0", "events/enable": "0",
            "osnoise/options": "OSNOISE_WORKLOAD NO_PANIC_ON_STOP NO_OSNOISE_IRQ_DISABLE NO_OSNOISE_PREEMPT_DISABLE",
            "available_tracers": "nop timerlat osnoise", "trace_clock": "local [mono] global",
            "per_cpu/cpu6/buffer_size_kb": "7", "trace": "old trace\n", "snapshot": "old snapshot\n",
            "per_cpu/cpu6/stats": "overrun: 0", "options/stacktrace": "0", "options/userstacktrace": "0",
            "function_profile_enabled": "0", "trace_marker": "",
        }
        for event in probe.EVENTS:
            values[f"events/{event}/enable"] = "0"
            values[f"events/{event}/filter"] = "none"
            values[f"events/{event}/trigger"] = "# Available triggers\n"
        for relative, value in values.items():
            self.put(relative, value)
        (self.root / "instances").mkdir()
        self.args = SimpleNamespace(cpu=6, duration=2, pm_qos_zero=True)

    def put(self, relative, value):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value)

    def test_default_inspection_does_not_write_or_fork(self):
        with patch.object(probe, "TRACEFS", self.root), patch.object(probe, "DEBUG_TRACEFS", self.root), \
                patch.object(probe.os, "sched_getaffinity", return_value={0, 6}), \
                patch.object(probe.sys, "stdout", io.StringIO()), \
                patch.object(probe.trace, "write") as write, patch.object(probe.os, "fork") as fork:
            self.assertEqual(probe.main([]), 0)
        write.assert_not_called()
        fork.assert_not_called()

    def test_nonroot_run_rejected_before_preflight(self):
        with patch.object(probe.os, "geteuid", return_value=1000), \
                patch.object(probe.os, "sched_getaffinity", return_value={0, 6}), \
                patch.object(probe, "prepare") as prepare:
            with self.assertRaises(SystemExit):
                probe.main(["--run"])
        prepare.assert_not_called()

    def test_tracefs_alias_mismatch_and_filters_are_rejected(self):
        other = self.output / "different"
        other.mkdir()
        self.assertFalse(probe.inspect(self.root, other, 6)["ready"])
        self.put("events/sched/sched_switch/filter", "prev_pid == 42")
        self.assertFalse(probe.inspect(self.root, self.root, 6)["ready"])

    def test_prepare_captures_all_event_enables_and_archives_without_mutation(self):
        original = probe.prepare(self.root, self.root, 6, self.output)
        for event in probe.EVENTS:
            self.assertEqual(original[f"events/{event}/enable"], "0")
        self.assertEqual((self.root / "trace").read_text(), "old trace\n")
        self.assertEqual((self.output / "original_trace.txt").read_text(), "old trace\n")

    def test_configure_and_restore_all_event_switches(self):
        original = probe.prepare(self.root, self.root, 6, self.output)
        probe.configure(self.root, 6)
        self.assertEqual(probe.trace.read(self.root, "current_tracer"), "nop")
        for event in probe.EVENTS:
            self.assertEqual(probe.trace.read(self.root, f"events/{event}/enable"), "1")
        restored = probe.trace.restore(self.root, original)
        self.assertTrue(restored["complete"])
        for relative, value in original.items():
            self.assertEqual(probe.trace.read(self.root, relative), value)

    def test_fixed_command_keeps_fifo80_and_explicit_tracemark(self):
        command = probe.command(self.args, self.output, 0)
        for flag in ("--priority=80", "--policy=fifo", "--affinity=6", "--mainaffinity=0",
                     "--default-system", "--breaktrace=2000", "--tracemark", "--mlockall"):
            self.assertIn(flag, command)
        self.assertNotIn("--nsecs", command)

    def evidence_files(self, maximum=3000, marker=True, cpu=6, stderr=""):
        (self.output / "cyclictest.json").write_text(json.dumps({"thread": {"0": {
            "cycles": 123, "max": maximum, "cpu": cpu}}, "resolution_in_ns": 0, "return_code": 0}))
        (self.output / "capture_trace.txt").write_text("hit latency threshold (3000 > 2000)" if marker else "trace")
        (self.output / "stderr.txt").write_text(stderr)

    def test_early_break_is_valid_diagnostic_without_full_duration_cycles(self):
        self.evidence_files()
        evidence = probe.result_evidence(self.output)
        self.assertTrue(evidence["valid"])
        self.assertEqual(evidence["cycles"], 123)
        self.assertTrue(evidence["threshold_marker_present"])
        self.assertIsNone(evidence["candidate_pass"])

    def test_missing_marker_wrong_cpu_and_startup_errors_invalidate_evidence(self):
        for arguments in ({"marker": False}, {"cpu": 3},
                          {"stderr": "WARN: unable to open trace_marker file"}):
            self.evidence_files(**arguments)
            self.assertFalse(probe.result_evidence(self.output)["valid"])

    def test_no_threshold_requires_no_marker_but_missing_json_fails(self):
        self.evidence_files(maximum=100, marker=False)
        self.assertTrue(probe.result_evidence(self.output)["valid"])
        (self.output / "cyclictest.json").unlink()
        self.assertFalse(probe.result_evidence(self.output)["valid"])

    def test_stop_launcher_escalates_and_refuses_unsafe_restoration(self):
        with patch.object(probe, "pid_exited", side_effect=[False, False, False]), \
                patch.object(probe, "signal_pid") as send:
            with self.assertRaises(probe.trace.ParentExitTimeout):
                probe.stop_launcher(51)
        self.assertEqual([call.args for call in send.call_args_list], [(51, signal.SIGINT), (51, signal.SIGKILL)])

    def test_watchdog_eof_keeps_deadline_and_configuration_armed(self):
        state = {"changes_started": False}
        with patch.object(probe.time, "monotonic", side_effect=[1, 2, 4]), \
                patch.object(probe, "pid_exited", return_value=True), \
                patch.object(probe.os, "read", side_effect=[b"C", b""]), \
                patch.object(probe.trace, "terminate_and_wait") as terminate:
            result = probe.watchdog_wait(10, 11, 3, state)
        self.assertTrue(state["changes_started"])
        self.assertIn("deadline", result)
        terminate.assert_called_once_with(11)

    def test_watchdog_acknowledgement_does_not_kill_parent(self):
        with patch.object(probe.time, "monotonic", return_value=1), \
                patch.object(probe, "pid_exited", return_value=True), \
                patch.object(probe.os, "read", return_value=b"D"), \
                patch.object(probe.trace, "terminate_and_wait") as terminate:
            result = probe.watchdog_wait(10, 11, 3, {})
        self.assertEqual(result, "cleanup acknowledged")
        terminate.assert_not_called()

    def test_recovery_stops_launcher_before_capture_or_restore(self):
        order = []
        with patch.object(probe, "stop_launcher", side_effect=lambda _fd: order.append("stop")), \
                patch.object(probe.trace, "save_capture", side_effect=lambda *_a: order.append("capture")), \
                patch.object(probe.trace, "restore", side_effect=lambda *_a: order.append("restore") or {"complete": True}):
            probe.recover(self.root, {}, 6, self.output, 11, True)
        self.assertEqual(order, ["stop", "capture", "restore"])

    def test_recovery_does_not_touch_tracefs_if_child_cannot_stop(self):
        with patch.object(probe, "stop_launcher", side_effect=probe.trace.ParentExitTimeout("hung child")), \
                patch.object(probe.trace, "save_capture") as capture, patch.object(probe.trace, "restore") as restore:
            with self.assertRaises(probe.trace.ParentExitTimeout):
                probe.recover(self.root, {}, 6, self.output, 11, True)
        capture.assert_not_called()
        restore.assert_not_called()

    def run_mocked_capture(self, configure_error=False, child_stop_error=False, guard_ready=True, broken_ack=False):
        stop = probe.trace.StopRequest(self.output / "STOP")
        order = []
        real_configure = probe.configure

        def configure(root, cpu):
            order.append("configure")
            real_configure(root, cpu)
            if configure_error:
                raise OSError("mock configure failure")

        def write(descriptor, data):
            order.append((descriptor, data))
            if broken_ack and data == b"D":
                raise BrokenPipeError("mock guardian already exited")
            return len(data)

        def stop_child(_descriptor):
            order.append("stop_child")
            if child_stop_error:
                raise probe.trace.ParentExitTimeout("mock hung child")

        original_restore = probe.trace.restore

        def restore(root, original):
            order.append("restore")
            return original_restore(root, original)

        with ExitStack() as stack:
            stack.enter_context(patch.object(probe.trace, "experiment_lock", return_value=nullcontext()))
            stack.enter_context(patch.object(probe.os, "sched_getaffinity", return_value={0, 6}))
            affinity = stack.enter_context(patch.object(probe.os, "sched_setaffinity"))
            stack.enter_context(patch.object(probe.os, "open", return_value=99))
            stack.enter_context(patch.object(probe.os, "close"))
            stack.enter_context(patch.object(probe.os, "write", side_effect=write))
            stack.enter_context(patch.object(probe.os, "waitpid", side_effect=lambda pid, _flags: (pid, 0)))
            stack.enter_context(patch.object(probe, "start_launcher", return_value={"pid": 100, "pidfd": 101, "gate": 102}))
            stack.enter_context(patch.object(probe, "start_watchdog", return_value={"pid": 200, "pidfd": 201, "control": 202, "ready": guard_ready}))
            stack.enter_context(patch.object(probe, "pid_exited", return_value=True))
            stack.enter_context(patch.object(probe, "wait_watchdog", return_value=0))
            stack.enter_context(patch.object(probe, "stop_launcher", side_effect=stop_child))
            stack.enter_context(patch.object(probe, "configure", side_effect=configure))
            stack.enter_context(patch.object(probe.trace, "restore", side_effect=restore))
            result = probe.run_capture(self.root, self.root, self.args, self.output, stop)
            affinity.assert_any_call(0, {0, 6})
        return result, order

    def test_gate_only_opens_after_guard_and_configuration_and_ack_after_restore(self):
        result, order = self.run_mocked_capture()
        self.assertLess(order.index((202, b"C")), order.index("configure"))
        self.assertLess(order.index("configure"), order.index((102, b"G")))
        self.assertLess(order.index("stop_child"), order.index("restore"))
        self.assertLess(order.index("restore"), order.index((202, b"D")))
        self.assertTrue(result["restoration"]["complete"])
        self.assertTrue(result["pm_qos_released"])

    def test_configuration_failure_never_releases_launcher_gate(self):
        result, order = self.run_mocked_capture(configure_error=True)
        self.assertNotIn((102, b"G"), order)
        self.assertTrue(result["restoration"]["complete"])
        self.assertIn((202, b"D"), order)

    def test_failed_guard_handshake_does_not_configure_trace(self):
        result, order = self.run_mocked_capture(guard_ready=False)
        self.assertNotIn("configure", order)
        self.assertNotIn("restore", order)
        self.assertNotIn((102, b"G"), order)
        self.assertFalse(result["restoration"]["tracefs_modified"])

    def test_live_child_blocks_restore_and_normal_watchdog_acknowledgement(self):
        result, order = self.run_mocked_capture(child_stop_error=True)
        self.assertNotIn("restore", order)
        self.assertNotIn((202, b"D"), order)
        self.assertFalse(result["restoration"]["complete"])
        self.assertTrue(result["watchdog_recovery_pending_parent_exit"])

    def test_broken_ack_pipe_does_not_skip_affinity_or_qos_cleanup(self):
        result, order = self.run_mocked_capture(broken_ack=True)
        self.assertTrue(result["restoration"]["complete"])
        self.assertTrue(result["pm_qos_released"])
        self.assertTrue(result["cleanup_errors"])
        self.assertEqual(result["status"], "error")


if __name__ == "__main__":
    unittest.main()
