"""Offline fake-tracefs tests; never start tracing, fork, or touch hardware."""

from contextlib import ExitStack, nullcontext
import importlib.util
import io
import json
from pathlib import Path
import signal
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch


# Adjacent copy for isolated candidate review; normal tests/ use scripts/.
ADJACENT_SCRIPT = Path(__file__).resolve().parent / "fr3_timerlat_probe.py"
SCRIPT = ADJACENT_SCRIPT if ADJACENT_SCRIPT.is_file() else Path(__file__).resolve().parents[1] / "scripts/fr3_timerlat_probe.py"
SPEC = importlib.util.spec_from_file_location("fr3_timerlat_probe", SCRIPT)
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)


def worker_info_fixture(cpu=6, priority=95):
    return {"pid": 1234, "comm": f"timerlat/{cpu}", "starttime_ticks": 123456,
            "kernel_thread": True, "uid": 0, "affinity": [cpu],
            "policy": probe.os.SCHED_FIFO, "policy_name": "SCHED_FIFO", "priority": priority}


class FakeWorker:
    def __init__(self, cpu, priority, stop=None):
        self.initial = worker_info_fixture(cpu)
        self.cpu = cpu
        self.modified = priority != 95

    def verify(self, priority):
        return worker_info_fixture(self.cpu, priority)

    def close(self):
        pass


class TimerlatProbeTests(unittest.TestCase):
    def setUp(self):
        find_patch = patch.object(probe, "find_worker_pids", return_value=[])
        prepare_patch = patch.object(probe, "prepare_worker", side_effect=FakeWorker)
        find_patch.start()
        prepare_patch.start()
        self.addCleanup(find_patch.stop)
        self.addCleanup(prepare_patch.stop)
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / "tracefs"
        self.output = Path(self.temporary.name) / "output"
        self.output.mkdir()
        self.values = {
            "current_tracer": "nop", "tracing_on": "1", "tracing_cpumask": "ffffff",
            "osnoise/cpus": "0-23", "osnoise/timerlat_period_us": "1000",
            "osnoise/stop_tracing_us": "0", "osnoise/stop_tracing_total_us": "0",
            "osnoise/print_stack": "0", "events/osnoise/enable": "0",
            "available_tracers": "nop function timerlat osnoise", "events/enable": "0",
            "osnoise/options": "OSNOISE_WORKLOAD NO_PANIC_ON_STOP "
                               "NO_OSNOISE_IRQ_DISABLE NO_OSNOISE_PREEMPT_DISABLE",
            "per_cpu/cpu6/buffer_size_kb": "1408", "trace": "old trace content\n",
            "snapshot": "old snapshot content\n", "per_cpu/cpu6/stats": "overrun: 0\n",
            "options/stacktrace": "0", "options/userstacktrace": "0",
            "function_profile_enabled": "0",
            "events/osnoise/irq_noise/trigger": "# Available triggers\n",
            "events/osnoise/irq_noise/filter": "none\n",
        }
        for relative, value in self.values.items():
            self.put(relative, value)
        (self.root / "instances").mkdir()

    def put(self, relative, value):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value)

    def args(self, qos=False, capture_stack=False):
        return SimpleNamespace(cpu=6, duration=1, threshold_us=100, pm_qos_zero=qos, priority=95,
                               capture_stack=capture_stack)

    def snapshot(self):
        return {name: probe.read(self.root, name) for name in probe.scalar_paths(6)}

    def test_inspection_does_not_mutate_tracefs(self):
        before = self.snapshot()
        result = probe.inspect_tracefs(self.root, 6)
        self.assertTrue(result["ready"])
        self.assertEqual(self.snapshot(), before)
        self.assertEqual((self.root / "trace").read_text(), "old trace content\n")

    def test_rejects_existing_tracer_events_instance_and_trigger(self):
        cases = [("current_tracer", "function"), ("events/enable", "X"),
                 ("events/osnoise/irq_noise/trigger", "traceoff:unlimited\n"),
                 ("events/osnoise/irq_noise/filter", "duration > 10000\n"),
                 ("options/stacktrace", "1")]
        for relative, value in cases:
            with self.subTest(relative=relative):
                old = (self.root / relative).read_text()
                self.put(relative, value)
                self.assertFalse(probe.inspect_tracefs(self.root, 6)["ready"])
                self.put(relative, old)
        (self.root / "instances/existing").mkdir()
        self.assertFalse(probe.inspect_tracefs(self.root, 6)["ready"])

    def test_missing_controls_and_unsafe_options_fail_closed(self):
        original = self.values["osnoise/options"]
        for flag in ["PANIC_ON_STOP", "OSNOISE_IRQ_DISABLE", "OSNOISE_PREEMPT_DISABLE"]:
            with self.subTest(flag=flag):
                self.put("osnoise/options", original.replace("NO_" + flag, flag))
                self.assertFalse(probe.inspect_tracefs(self.root, 6)["ready"])
        self.put("osnoise/options", original.replace("OSNOISE_WORKLOAD", "NO_OSNOISE_WORKLOAD"))
        self.assertFalse(probe.inspect_tracefs(self.root, 6)["ready"])
        self.put("osnoise/options", original)
        (self.root / "osnoise/print_stack").unlink()
        self.assertFalse(probe.inspect_tracefs(self.root, 6)["ready"])

    def test_lazy_buffer_size_refused_before_mutation(self):
        self.put("per_cpu/cpu6/buffer_size_kb", "7 (expanded: 1408)")
        result = probe.inspect_tracefs(self.root, 6)
        self.assertFalse(result["ready"])
        self.assertTrue(any("lazily" in item for item in result["conflicts"]))

    def test_prepare_archives_original_text_without_mutation(self):
        before = self.snapshot()
        self.assertEqual(probe.prepare(self.root, 6, self.output), before)
        self.assertEqual(self.snapshot(), before)
        self.assertEqual((self.output / "original_trace.txt").read_text(), "old trace content\n")
        self.assertEqual((self.output / "original_snapshot.txt").read_text(), "old snapshot content\n")
        self.assertEqual(json.loads((self.output / "original_config.json").read_text()), before)

    def test_changed_state_during_preparation_is_rejected(self):
        original_archive = probe.archive

        def changing_archive(source, destination):
            result = original_archive(source, destination)
            self.put("tracing_cpumask", "40")
            return result

        with patch.object(probe, "archive", side_effect=changing_archive):
            with self.assertRaisesRegex(RuntimeError, "changed"):
                probe.prepare(self.root, 6, self.output)

    def test_configure_is_single_cpu_and_restore_round_trip(self):
        before = self.snapshot()
        probe.configure(self.root, self.args())
        self.assertEqual(probe.read(self.root, "osnoise/cpus"), "6")
        self.assertEqual(probe.read(self.root, "tracing_cpumask"), "40")
        self.assertEqual(probe.read(self.root, "osnoise/stop_tracing_us"), "0")
        self.assertEqual(probe.read(self.root, "osnoise/stop_tracing_total_us"), "100")
        self.assertEqual(probe.read(self.root, "osnoise/print_stack"), "0")
        result = probe.restore(self.root, before)
        self.assertTrue(result["complete"])
        self.assertFalse(result["buffer_contents_restored"])
        self.assertEqual(self.snapshot(), before)
        self.assertEqual(probe.cpu_mask(40), "100,00000000")

    def test_stack_capture_requires_explicit_opt_in(self):
        self.assertFalse(probe.parse_args([]).capture_stack)
        self.assertTrue(probe.parse_args(["--capture-stack"]).capture_stack)
        probe.configure(self.root, self.args(capture_stack=True))
        self.assertEqual(probe.read(self.root, "osnoise/print_stack"), "100")

    def test_restore_continues_after_one_write_failure(self):
        before = self.snapshot()
        probe.configure(self.root, self.args())
        real_write = probe.write

        def rejecting_write(root, relative, value):
            if relative == "osnoise/cpus":
                raise OSError("injected write failure")
            return real_write(root, relative, value)

        with patch.object(probe, "write", side_effect=rejecting_write):
            result = probe.restore(self.root, before)
        self.assertFalse(result["complete"])
        self.assertEqual(probe.read(self.root, "current_tracer"), "nop")
        self.assertEqual(probe.read(self.root, "events/osnoise/enable"), "0")
        self.assertEqual(probe.read(self.root, "osnoise/print_stack"), "0")

    def test_stop_file_and_signal(self):
        stop = probe.StopRequest(self.output / "STOP")
        self.assertFalse(stop.requested())
        stop.signal(signal.SIGTERM, None)
        self.assertTrue(stop.requested())
        self.assertIn("signal", stop.reason)
        stop.path.touch()
        self.assertTrue(stop.requested())
        self.assertEqual(stop.reason, "STOP file")

    def test_watchdog_waits_for_parent_exit_on_eof(self):
        with patch.object(probe.time, "monotonic", return_value=1), \
                patch.object(probe.select, "select", side_effect=[([11], [], []), ([12], [], [])]) as select_mock, \
                patch.object(probe.os, "read", return_value=b""):
            self.assertEqual(probe.watchdog_wait(11, 12, 10), "parent pipe closed")
            self.assertEqual(select_mock.call_args_list[-1].args, ([12], [], [], 1.0))

    def test_watchdog_deadline_kills_by_pidfd_then_waits(self):
        with patch.object(probe.time, "monotonic", return_value=11), \
                patch.object(probe.select, "select", return_value=([12], [], [])) as select_mock, \
                patch.object(probe.signal, "pidfd_send_signal", create=True) as kill_mock:
            self.assertIn("deadline", probe.watchdog_wait(11, 12, 10))
            kill_mock.assert_called_once_with(12, signal.SIGKILL)
            select_mock.assert_called_once_with([12], [], [], 10.0)

    def test_eof_does_not_cancel_watchdog_deadline(self):
        with patch.object(probe.time, "monotonic", side_effect=[1, 2, 11]), \
                patch.object(probe.select, "select", side_effect=[([11], [], []), ([], [], []), ([12], [], [])]), \
                patch.object(probe.os, "read", return_value=b""), \
                patch.object(probe.signal, "pidfd_send_signal", create=True) as kill_mock:
            self.assertIn("deadline", probe.watchdog_wait(11, 12, 10))
            kill_mock.assert_called_once_with(12, signal.SIGKILL)

    def test_unkillable_parent_does_not_authorize_concurrent_restore(self):
        with patch.object(probe.select, "select", return_value=([], [], [])), \
                patch.object(probe.signal, "pidfd_send_signal", create=True):
            with self.assertRaises(probe.ParentExitTimeout):
                probe.terminate_and_wait(12)

    def test_watchdog_accepts_normal_cleanup_without_signalling(self):
        with patch.object(probe.time, "monotonic", return_value=1), \
                patch.object(probe.select, "select", return_value=([11], [], [])), \
                patch.object(probe.os, "read", return_value=b"D"), \
                patch.object(probe.signal, "pidfd_send_signal", create=True) as kill_mock:
            self.assertEqual(probe.watchdog_wait(11, 12, 10), "normal cleanup acknowledged")
            kill_mock.assert_not_called()

    def run_mocked_capture(self, fail_configure=False):
        stop = probe.StopRequest(self.output / "STOP")
        real_configure = probe.configure
        actions = []

        def fake_configure(root, args, stop_argument=None):
            actions.append("configure")
            worker = real_configure(root, args, stop_argument)
            if fail_configure:
                raise OSError("injected configure failure")
            stop.reason = "STOP file"
            return worker

        def fake_write(fd, data):
            actions.append((fd, data))
            return len(data)

        with ExitStack() as stack:
            stack.enter_context(patch.object(probe, "experiment_lock", return_value=nullcontext()))
            stack.enter_context(patch.object(probe, "start_watchdog", return_value=(777, 888)))
            stack.enter_context(patch.object(probe.os, "sched_getaffinity", return_value={0, 6}))
            stack.enter_context(patch.object(probe.os, "sched_setaffinity"))
            stack.enter_context(patch.object(probe.os, "open", return_value=999))
            stack.enter_context(patch.object(probe.os, "write", side_effect=fake_write))
            close = stack.enter_context(patch.object(probe.os, "close"))
            stack.enter_context(patch.object(probe.os, "waitpid", return_value=(777, 0)))
            stack.enter_context(patch.object(probe, "configure", side_effect=fake_configure))
            result = probe.run_capture(self.root, self.args(qos=True), self.output, stop)
            self.assertIn(999, [call.args[0] for call in close.call_args_list])
        self.assertLess(actions.index((999, b"\0\0\0\0")), actions.index("configure"))
        self.assertIn((888, b"D"), actions)
        return result

    def test_capture_holds_qos_and_restores_on_stop(self):
        before = self.snapshot()
        result = self.run_mocked_capture()
        self.assertEqual(result["stop_reason"], "STOP file")
        self.assertTrue(result["restoration"]["complete"])
        self.assertTrue(result["pm_qos_released"])
        self.assertFalse(result["capture_stack_every_irq"])
        self.assertEqual(self.snapshot(), before)
        self.assertIsNone(result["candidate_pass"])

    def test_configure_error_still_restores_and_archives(self):
        before = self.snapshot()
        result = self.run_mocked_capture(fail_configure=True)
        self.assertIn("configure failure", result["error"])
        self.assertTrue(result["restoration"]["complete"])
        self.assertEqual(self.snapshot(), before)
        self.assertTrue((self.output / "capture_trace.txt").is_file())

    def test_default_main_only_inspects(self):
        with patch.object(probe, "TRACEFS", self.root), \
                patch.object(probe.sys, "stdout", io.StringIO()), \
                patch.object(probe, "run_capture") as run:
            self.assertEqual(probe.main([]), 0)
            run.assert_not_called()

    def test_output_accepts_existing_empty_directory_without_changing_owner(self):
        repo = Path(self.temporary.name) / "repo"
        existing = repo / "runs/capture"
        existing.mkdir(parents=True, mode=0o700)
        before = existing.stat()
        with patch.object(probe, "ROOT", repo):
            self.assertEqual(probe.prepare_output_directory(existing), existing.resolve())
        after = existing.stat()
        self.assertEqual((before.st_uid, before.st_gid, before.st_mode),
                         (after.st_uid, after.st_gid, after.st_mode))
        (existing / "STOP").touch()
        self.assertTrue((existing / "STOP").exists())

    def test_output_rejects_nonempty_outside_and_symlink_escape(self):
        repo = Path(self.temporary.name) / "repo"
        existing = repo / "runs/capture"
        existing.mkdir(parents=True)
        (existing / "keep.txt").write_text("keep")
        outside = Path(self.temporary.name) / "outside"
        outside.mkdir()
        link = repo / "runs/escape"
        link.symlink_to(outside, target_is_directory=True)
        with patch.object(probe, "ROOT", repo):
            for invalid in (existing, outside, link, repo / "runs"):
                with self.subTest(path=invalid), self.assertRaises(ValueError):
                    probe.prepare_output_directory(invalid)
            created = probe.prepare_output_directory(repo / "runs/new")
            self.assertTrue(created.is_dir())
        self.assertEqual((existing / "keep.txt").read_text(), "keep")


class PriorityWorkerTests(unittest.TestCase):
    def context(self, initial=None):
        stack = ExitStack()
        self.addCleanup(stack.close)
        state = {"info": initial or worker_info_fixture()}
        stack.enter_context(patch.object(probe, "find_worker_pids", return_value=[1234]))
        stack.enter_context(patch.object(probe, "worker_info", side_effect=lambda _pid: dict(state["info"])))
        stack.enter_context(patch.object(probe.os, "pidfd_open", return_value=88, create=True))
        stack.enter_context(patch.object(probe.select, "select", return_value=([], [], [])))
        stack.enter_context(patch.object(probe.time, "sleep"))
        close = stack.enter_context(patch.object(probe.os, "close"))

        def change_priority(pid, policy, parameter):
            state["info"]["priority"] = parameter.sched_priority

        setter = stack.enter_context(patch.object(probe.os, "sched_setscheduler", side_effect=change_priority))
        return stack, state, setter, close

    def test_explicit_80_changes_only_verified_new_worker(self):
        _, _, setter, close = self.context()
        worker = probe.prepare_worker(6, 80)
        self.assertEqual(worker.verify(80)["priority"], 80)
        self.assertTrue(worker.modified)
        setter.assert_called_once_with(1234, probe.os.SCHED_FIFO, probe.os.sched_param(80))
        worker.close()
        close.assert_called_once_with(88)

    def test_default_95_never_calls_setter(self):
        _, _, setter, _ = self.context()
        self.assertEqual(probe.parse_args([]).priority, 95)
        worker = probe.prepare_worker(6, 95)
        self.assertFalse(worker.modified)
        setter.assert_not_called()
        worker.close()

    def test_wrong_identity_affinity_or_initial_policy_is_rejected(self):
        for key, value in [("comm", "timerlat/17"), ("uid", 1000), ("kernel_thread", False),
                           ("affinity", [0, 6]), ("priority", 80), ("policy", probe.os.SCHED_RR)]:
            with self.subTest(key=key):
                initial = worker_info_fixture()
                initial[key] = value
                stack, _, setter, _ = self.context(initial)
                try:
                    with self.assertRaises(RuntimeError):
                        probe.prepare_worker(6, 80)
                    setter.assert_not_called()
                finally:
                    stack.close()

    def test_multiple_matching_workers_are_rejected(self):
        _, _, setter, _ = self.context()
        with patch.object(probe, "find_worker_pids", return_value=[1234, 5678]):
            with self.assertRaisesRegex(RuntimeError, "Multiple"):
                probe.prepare_worker(6, 80)
        setter.assert_not_called()

    def test_wait_for_fifo95_initialization(self):
        _, _, setter, _ = self.context()
        first = worker_info_fixture()
        first.update(policy=probe.os.SCHED_OTHER, priority=0)
        with patch.object(probe, "worker_info", side_effect=[first, worker_info_fixture(),
                                                            worker_info_fixture(), worker_info_fixture(priority=80)]):
            worker = probe.prepare_worker(6, 80)
        setter.assert_called_once()
        worker.close()

    def test_discovery_timeout_and_stop_never_change_priority(self):
        _, _, setter, _ = self.context()
        with patch.object(probe, "find_worker_pids", return_value=[]), \
                patch.object(probe.time, "monotonic", side_effect=[0, 0, 3]):
            with self.assertRaisesRegex(RuntimeError, "Timed out"):
                probe.prepare_worker(6, 80)
        with self.assertRaisesRegex(RuntimeError, "Stop requested"):
            probe.prepare_worker(6, 80, SimpleNamespace(requested=lambda: True))
        setter.assert_not_called()

    def test_reused_pid_closes_handle_without_priority_change(self):
        _, _, setter, close = self.context()
        replaced = worker_info_fixture()
        replaced["starttime_ticks"] += 1
        with patch.object(probe, "worker_info", side_effect=[worker_info_fixture(), replaced]):
            with self.assertRaisesRegex(RuntimeError, "identity changed"):
                probe.prepare_worker(6, 80)
        setter.assert_not_called()
        close.assert_called_once_with(88)

    def test_existing_worker_prevents_any_tracefs_write(self):
        with patch.object(probe, "find_worker_pids", return_value=[1234]), \
                patch.object(probe, "write") as writer:
            with self.assertRaisesRegex(RuntimeError, "already exists"):
                probe.configure(Path("/not-real"), SimpleNamespace(cpu=6))
        writer.assert_not_called()

    def test_trace_is_enabled_only_after_priority_setup(self):
        order = []
        args = SimpleNamespace(cpu=6, threshold_us=2000, capture_stack=False, priority=80)

        def prepare(cpu, priority, stop):
            order.append("prepare80")
            return FakeWorker(cpu, priority)

        with patch.object(probe, "find_worker_pids", return_value=[]), \
                patch.object(probe, "write", side_effect=lambda _root, key, value: order.append((key, value))), \
                patch.object(probe, "read", return_value="0"), \
                patch.object(probe, "prepare_worker", side_effect=prepare):
            result = probe.configure(Path("/not-real"), args)
        self.assertLess(order.index(("current_tracer", "timerlat")), order.index("prepare80"))
        self.assertLess(order.index("prepare80"), order.index(("tracing_on", 1)))
        self.assertEqual(result["after_trace_on"]["priority"], 80)


if __name__ == "__main__":
    unittest.main()
