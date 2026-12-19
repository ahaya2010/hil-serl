"""Offline checks only: no NIC changes, ping, PM QoS request or robot access."""

import argparse
from contextlib import nullcontext
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("network_probe", ROOT / "scripts/fr3_network_latency_probe.py")
PROBE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PROBE)


class ParserTests(unittest.TestCase):
    def test_coalesce_exact_field_not_similar_fields(self):
        self.assertEqual(PROBE.parse_coalesce("rx-usecs-irq: 100\nrx-usecs:\t3\nrx-usecs-high: 50\n"), 3)
        for text in ("rx-usecs-high: 3\n", "rx-usecs: n/a\n", "rx-usecs: 3\nrx-usecs: 0\n"):
            with self.assertRaises(ValueError):
                PROBE.parse_coalesce(text)
        self.assertEqual(PROBE.parse_driver("driver: e1000e\nversion: 6.8\n"), "e1000e")

    def test_rtt_loss_duplicates_spikes_and_actual_timestamps(self):
        result = PROBE.parse_ping(
            "[1720000000.123456] 64 bytes from test: icmp_seq=1 ttl=64 time=0.200 ms\n"
            "[1720000000.133456] 64 bytes from test: icmp_seq=2 ttl=64 time=1.200 ms\n"
            "[1720000000.133556] 64 bytes from test: icmp_seq=2 ttl=64 time=1.300 ms (DUP!)\n"
            "[1720000000.143456] no answer yet for icmp_seq=3\n"
            "64 bytes from test: icmp_seq=4 ttl=64 time=2.000 ms\n"
            "4 packets transmitted, 3 received, +1 duplicates, 25% packet loss, time 30ms\n")
        self.assertTrue(result["complete_rtt_parse"])
        self.assertEqual(result["exact_rtt_samples"], 3)
        self.assertEqual(result["duplicate_reply_lines"], 1)
        self.assertEqual(result["loss_percent_computed"], 25)
        self.assertEqual(result["rtt_ms"]["p50"], 1.2)
        self.assertEqual(result["rtt_ms"]["p99_9"], 2)
        self.assertEqual(result["counts_strictly_above_ms"], {"1": 2, "2": 0})
        self.assertEqual(result["spikes"][0]["observed_unix_timestamp"], "1720000000.133456")
        self.assertIsNone(result["spikes"][1]["observed_unix_timestamp"])

    def test_censoring_or_inconsistent_counts_do_not_look_complete(self):
        censored = PROBE.parse_ping("64 bytes: icmp_seq=1 ttl=64 time<1 ms\n"
                                   "1 packets transmitted, 1 received, 0% packet loss\n")
        self.assertFalse(censored["complete_rtt_parse"])
        self.assertIsNone(censored["rtt_ms"]["max"])
        self.assertEqual(censored["censored_rtt_samples"][0]["upper_bound_ms"], 1)
        self.assertFalse(PROBE.parse_ping("2 packets transmitted, 1 received, 50% packet loss\n")["complete_rtt_parse"])
        self.assertFalse(PROBE.parse_ping("")["complete_rtt_parse"])

    def test_zero_replies_are_loss_not_zero_latency(self):
        result = PROBE.parse_ping("2 packets transmitted, 0 received, +2 errors, 100% packet loss, time 20ms\n")
        self.assertTrue(result["complete_rtt_parse"])
        self.assertEqual(result["loss_percent_computed"], 100)
        self.assertIsNone(result["rtt_ms"]["max"])


class SafetyTests(unittest.TestCase):
    def test_inspect_cannot_send_ping_or_write_coalesce(self):
        args = argparse.Namespace(run=False, interface="test0", output=None, duration=600, pm_qos_zero=False)
        with patch.object(PROBE, "parse_args", return_value=args), \
                patch.object(PROBE, "checked", return_value="driver: e1000e\n"), \
                patch.object(PROBE, "snapshot", return_value={}), \
                patch.object(PROBE, "numeric_host") as host, \
                patch.object(PROBE, "set_coalesce") as change, \
                patch.object(PROBE.subprocess, "Popen") as spawn, patch("builtins.print"):
            self.assertEqual(PROBE.main([]), 0)
        host.assert_not_called()
        change.assert_not_called()
        spawn.assert_not_called()

    def test_run_nonroot_rejected_before_inspection(self):
        with patch.object(PROBE, "parse_args", return_value=argparse.Namespace(run=True)), \
                patch.object(PROBE.os, "geteuid", return_value=1000), \
                patch.object(PROBE, "checked") as inspect:
            with self.assertRaises(SystemExit):
                PROBE.main([])
        inspect.assert_not_called()

    def test_restore_requires_readback_and_uses_captured_value(self):
        with patch.object(PROBE, "current_coalesce", side_effect=[0, 3]), \
                patch.object(PROBE, "set_coalesce") as change:
            result = PROBE.restore_coalesce("test0", 3)
        change.assert_called_once_with("test0", 3)
        self.assertTrue(result["verified"])
        with patch.object(PROBE, "current_coalesce", side_effect=RuntimeError("unreadable")):
            self.assertFalse(PROBE.restore_coalesce("test0", 3)["verified"])

    def test_failed_stage_restores_and_disarms_only_after_verification(self):
        args = argparse.Namespace(interface="test0", pm_qos_zero=False)
        watchdog = Mock()
        watchdog.finish.return_value = {"finished": True, "exit_code": 0}
        with tempfile.TemporaryDirectory() as temporary, \
                patch.object(PROBE, "current_coalesce", return_value=3), \
                patch.object(PROBE, "RestoreWatchdog", return_value=watchdog), \
                patch.object(PROBE, "qos_request", return_value=nullcontext()), \
                patch.object(PROBE, "run_stage", side_effect=RuntimeError("simulated failure")), \
                patch.object(PROBE, "restore_coalesce", return_value={"verified": True}) as restore:
            report = PROBE.run_experiment(args, "test-host", Path(temporary))
            self.assertFalse(report["comparison_completed"])
            self.assertIn("simulated failure", report["error"])
        restore.assert_called_once_with("test0", 3)
        watchdog.finish.assert_called_once_with(True)

    def test_successful_aba_keeps_qos_context_across_every_stage(self):
        args = argparse.Namespace(interface="test0", pm_qos_zero=True)
        watchdog = Mock()
        watchdog.finish.return_value = {"finished": True, "exit_code": 0}
        qos = Mock()
        qos.__enter__ = Mock()
        qos.__exit__ = Mock()
        before = {key: {} for key in ("link", "irq_affinity", "eee", "driver")}
        calls = []

        def stage(_args, _host, _directory, name, value, _stop, _watchdog):
            self.assertEqual(qos.__enter__.call_count, 1)
            self.assertEqual(qos.__exit__.call_count, 0)
            calls.append((name, value))
            return {"stage_complete": True, "before": before.copy()}

        with tempfile.TemporaryDirectory() as temporary, \
                patch.object(PROBE, "current_coalesce", side_effect=[3, 3, 3, 0]), \
                patch.object(PROBE, "set_coalesce") as change, \
                patch.object(PROBE, "RestoreWatchdog", return_value=watchdog), \
                patch.object(PROBE, "qos_request", return_value=qos), \
                patch.object(PROBE, "run_stage", side_effect=stage), \
                patch.object(PROBE, "restore_coalesce", return_value={"verified": True}):
            report = PROBE.run_experiment(args, "test-host", Path(temporary))
        self.assertTrue(report["comparison_completed"])
        self.assertEqual(calls, [("baseline", 3), ("coalesce_off", 0), ("baseline_repeat", 3)])
        self.assertEqual([call.args for call in change.call_args_list], [("test0", 0), ("test0", 3)])
        self.assertEqual(qos.__exit__.call_count, 1)

    def test_qos_descriptor_closes_on_exception(self):
        audit = {}
        with patch.object(PROBE.os, "open", return_value=99), \
                patch.object(PROBE.os, "write", return_value=4), \
                patch.object(PROBE.os, "close") as close:
            with self.assertRaises(RuntimeError):
                with PROBE.qos_request(True, audit):
                    raise RuntimeError("stop")
        close.assert_called_once_with(99)
        self.assertTrue(audit["released"])

    def test_ping_command_is_bounded_and_has_no_unsupported_flag(self):
        args = argparse.Namespace(cpu=6, interface="test0", duration=600)
        command = PROBE.ping_command(args, "test-host")
        self.assertEqual(command[command.index("-c", 3) + 1], "60000")
        self.assertEqual(command[command.index("-w") + 1], "610")
        self.assertNotIn("-3", command)
        self.assertNotIn("-f", command)

    def test_watchdog_pipe_eof_recovers_and_normal_disarm_does_not(self):
        # Forked child inherits mock: no ethtool, syscall tuning or hardware IO.
        for restored in (False, True):
            with self.subTest(restored=restored), tempfile.TemporaryDirectory() as temporary, \
                    patch.object(PROBE, "restore_coalesce", return_value={"verified": True}), \
                    patch.object(PROBE, "command", side_effect=AssertionError("Hardware command forbidden")):
                directory = Path(temporary)
                watchdog = PROBE.RestoreWatchdog("test0", 3, directory)
                status = watchdog.finish(restored)
                result = json.loads((directory / "watchdog.json").read_text())
                self.assertEqual(status["exit_code"], 0)
                self.assertEqual(result["disarmed"], restored)
                if not restored:
                    self.assertTrue(result["recovery"]["verified"])

    def test_watchdog_retains_lock_lifetime_for_possible_orphan_ping(self):
        with tempfile.TemporaryDirectory() as temporary, \
                patch.object(PROBE, "restore_coalesce", return_value={"verified": True}), \
                patch.object(PROBE, "command", side_effect=AssertionError("Hardware command forbidden")):
            directory = Path(temporary)
            watchdog = PROBE.RestoreWatchdog("test0", 3, directory)
            watchdog.prepare_ping(0.2)
            started = PROBE.time.monotonic()
            result = watchdog.finish(True)  # An outstanding ping prevents disarm.
            self.assertGreaterEqual(PROBE.time.monotonic() - started, 0.15)
            recovery = json.loads((directory / "watchdog.json").read_text())
            self.assertEqual(result["exit_code"], 0)
            self.assertFalse(recovery["disarmed"])
            self.assertTrue(recovery["orphan_ping_lifetime_bound_expired"])


if __name__ == "__main__":
    unittest.main()
