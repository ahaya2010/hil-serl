#!/usr/bin/python3
"""Capture the actual FIFO80 cyclictest path with bounded tracefs recovery.

Default: inspect only. Explicit --run requires root. No robot interfaces,
mounts, installations, driver changes or persistent system settings are used.
The trace is diagnostic; tracing overhead means it is not an acceptance test.
"""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import select
import signal
import struct
import sys
import time
import uuid


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("fr3_trace_helpers", Path(__file__).with_name("fr3_timerlat_probe.py"))
trace = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(trace)
TRACEFS = Path("/sys/kernel/tracing")
DEBUG_TRACEFS = Path("/sys/kernel/debug/tracing")
CYCLICTEST = "/usr/bin/cyclictest"
EVENTS = (
    "sched/sched_switch", "sched/sched_waking", "sched/sched_wakeup",
    "timer/hrtimer_expire_entry", "timer/hrtimer_expire_exit",
    "irq_vectors/local_timer_entry", "irq_vectors/local_timer_exit",
    "irq/irq_handler_entry", "irq/irq_handler_exit",
    "irq/softirq_entry", "irq/softirq_exit",
)
BREAK_US = 2000


def inspect(root, debug_root, cpu, require_write=False):
    result = trace.inspect_tracefs(root, cpu)
    result["probe"] = "cyclictest FIFO80 with nop tracepoints, no timerlat worker"
    try:
        a, b = root.stat(), debug_root.stat()
        if (a.st_dev, a.st_ino) != (b.st_dev, b.st_ino):
            result["conflicts"].append("debugfs tracing and tracefs do not identify the same directory")
        for relative in ("trace_marker", "tracing_on"):
            if not (debug_root / relative).is_file():
                result["conflicts"].append(f"Missing debugfs tracing control: {relative}")
            if require_write:
                # Open without writing: cyclictest must not fall back to mounting debugfs.
                descriptor = os.open(debug_root / relative, os.O_WRONLY | os.O_CLOEXEC)
                os.close(descriptor)
        for event in EVENTS:
            relative = f"events/{event}/enable"
            result["values"][relative] = trace.read(root, relative)
            if result["values"][relative] != "0":
                result["conflicts"].append(f"Event already enabled: {event}")
            if trace.read(root, f"events/{event}/filter") not in {"none", "0"}:
                result["conflicts"].append(f"Existing filter would hide evidence: {event}")
        result["trace_clock"] = trace.read(root, "trace_clock")
    except (OSError, UnicodeError) as error:
        result["errors"].append(str(error))
    result["ready"] = not result["conflicts"] and not result["errors"]
    return result


def prepare(root, debug_root, cpu, directory):
    initial = inspect(root, debug_root, cpu, require_write=True)
    trace.write_json(directory / "preflight.json", initial)
    if not initial["ready"]:
        raise RuntimeError("Tracefs is unavailable or already in use; see preflight.json")
    keys = trace.scalar_paths(cpu) + tuple(f"events/{event}/enable" for event in EVENTS)
    original = {key: initial["values"][key] for key in keys}
    trace.write_json(directory / "original_config.json", original)
    trace.archive(root / "trace", directory / "original_trace.txt")
    if (root / "snapshot").exists():
        trace.archive(root / "snapshot", directory / "original_snapshot.txt")
    repeated = inspect(root, debug_root, cpu, require_write=True)
    if not repeated["ready"] or any(repeated["values"].get(key) != value for key, value in original.items()):
        raise RuntimeError("Trace configuration changed during preparation")
    return original


def configure(root, cpu):
    trace.write(root, "tracing_on", 0)
    trace.write(root, "tracing_cpumask", trace.cpu_mask(cpu))
    trace.write(root, f"per_cpu/cpu{cpu}/buffer_size_kb", 4096)
    # Existing text was archived; the ring buffer itself cannot be restored.
    trace.write(root, "trace", "")
    for event in EVENTS:
        trace.write(root, f"events/{event}/enable", 1)
    if trace.read(root, "current_tracer") != "nop":
        raise RuntimeError("Another program changed current_tracer")
    trace.write(root, "tracing_on", 1)


def command(args, directory, auxiliary_cpu):
    return [CYCLICTEST, f"--duration={args.duration}s", f"--affinity={args.cpu}",
            f"--mainaffinity={auxiliary_cpu}", "--threads=1", "--priority=80", "--policy=fifo",
            "--interval=1000", "--mlockall", "--default-system", "--quiet",
            f"--breaktrace={BREAK_US}", "--tracemark", "--histogram=10000",
            f"--histfile={directory / 'histogram.txt'}", f"--json={directory / 'cyclictest.json'}"]


def pid_exited(descriptor, timeout=0):
    return bool(select.select([descriptor], [], [], timeout)[0])


def signal_pid(descriptor, number):
    try:
        signal.pidfd_send_signal(descriptor, number)
    except ProcessLookupError:
        pass


def stop_launcher(descriptor):
    """Do not restore tracing until the process able to write tracing_on exits."""
    if pid_exited(descriptor):
        return
    signal_pid(descriptor, signal.SIGINT)
    if not pid_exited(descriptor, 3.0):
        signal_pid(descriptor, signal.SIGKILL)
        if not pid_exited(descriptor, 5.0):
            raise trace.ParentExitTimeout("cyclictest did not exit; do not restore tracefs concurrently")


def start_launcher(arguments, directory):
    """Fork a child which cannot exec until the watchdog and tracing are ready."""
    read_fd, gate_fd = os.pipe2(os.O_CLOEXEC)
    try:
        child = os.fork()
    except BaseException:
        os.close(read_fd)
        os.close(gate_fd)
        raise
    if child:
        os.close(read_fd)
        try:
            descriptor = os.pidfd_open(child)
        except BaseException:
            # Closing the sole gate writer makes the non-executing child exit.
            os.close(gate_fd)
            os.waitpid(child, 0)
            raise
        return {"pid": child, "pidfd": descriptor, "gate": gate_fd}
    try:
        os.close(gate_fd)
        os.setsid()
        for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(number, signal.SIG_DFL)
        if os.read(read_fd, 1) != b"G":
            os._exit(125)
        os.close(read_fd)
        for name, target in (("stdout.txt", 1), ("stderr.txt", 2)):
            descriptor = os.open(directory / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
            os.dup2(descriptor, target)
            if descriptor != target:
                os.close(descriptor)
        os.execv(arguments[0], arguments)
    except BaseException:
        os._exit(126)


def watchdog_wait(control_fd, parent_fd, deadline, state):
    """C arms restoration, D acknowledges cleanup; EOF never cancels deadline."""
    closed = False
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            trace.terminate_and_wait(parent_fd)
            return "controller deadline exceeded"
        descriptor = parent_fd if closed else control_fd
        if not pid_exited(descriptor, min(remaining, 1.0)):
            continue
        if closed:
            return "controller exited"
        message = os.read(control_fd, 1)
        if message == b"D":
            return "cleanup acknowledged"
        if message == b"C":
            state["changes_started"] = True
        else:
            closed = True


def recover(root, original, cpu, directory, launcher_fd, changes_started):
    stop_launcher(launcher_fd)
    result = {"launcher_stopped": True}
    if not changes_started:
        result["restoration"] = {"complete": True, "tracefs_modified": False}
        return result
    try:
        result["capture"] = trace.save_capture(root, cpu, directory, "watchdog")
    except BaseException as error:
        result["capture_error"] = repr(error)
    finally:
        result["restoration"] = trace.restore(root, original)
    return result


def start_watchdog(root, original, args, directory, launcher):
    """Guardian inherits the lock and QoS FD, closes the launch gate writer."""
    parent_fd = os.pidfd_open(os.getpid())
    control_read, control_write = os.pipe2(os.O_CLOEXEC)
    ready_read, ready_write = os.pipe2(os.O_CLOEXEC)
    try:
        child = os.fork()
    except BaseException:
        for descriptor in (parent_fd, control_read, control_write, ready_read, ready_write):
            os.close(descriptor)
        raise
    if child:
        for descriptor in (parent_fd, control_read, ready_write):
            os.close(descriptor)
        descriptor = os.pidfd_open(child)
        # Keep the handle on handshake failure so parent cleanup can acknowledge
        # that neither launcher nor tracing was started.
        ready = pid_exited(ready_read, 5.0) and os.read(ready_read, 1) == b"R"
        os.close(ready_read)
        return {"pid": child, "pidfd": descriptor, "control": control_write, "ready": ready}
    state = {"changes_started": False}
    acknowledged = False
    try:
        for descriptor in (control_write, ready_read, launcher["gate"]):
            os.close(descriptor)
        os.setsid()
        for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(number, signal.SIG_IGN)
        os.write(ready_write, b"R")
        os.close(ready_write)
        reason = watchdog_wait(control_read, parent_fd, time.monotonic() + args.duration + 60, state)
        acknowledged = reason == "cleanup acknowledged"
        if acknowledged:
            # Logging failure here must not kill an already-clean controller.
            trace.write_json(directory / "watchdog.json", {"action": reason, "timestamp_utc": trace.utc_now()})
            os._exit(0)
        result = recover(root, original, args.cpu, directory, launcher["pidfd"], state["changes_started"])
        result["reason"] = reason
        trace.write_json(directory / "watchdog.json", result)
        os._exit(0 if result["restoration"]["complete"] else 2)
    except BaseException as error:
        try:
            if acknowledged:
                os._exit(2)
            if isinstance(error, trace.ParentExitTimeout):
                result = {"manual_recovery_required": True, "restoration": {"complete": False}}
            else:
                trace.terminate_and_wait(parent_fd)
                # A control-pipe error can occur with an unread C notification.
                # After both writers are stopped, conservatively restore the
                # reviewed snapshot instead of assuming no changes happened.
                result = recover(root, original, args.cpu, directory, launcher["pidfd"], True)
            result["error"] = repr(error)
            trace.write_json(directory / "watchdog.json", result)
        except BaseException:
            pass
        finally:
            os._exit(2)


def wait_watchdog(guard):
    # At this point the launcher is dead and tracefs has been restored, so a
    # reporting-only guardian can safely be terminated if it does not exit.
    if not pid_exited(guard["pidfd"], 10.0):
        signal_pid(guard["pidfd"], signal.SIGKILL)
        if not pid_exited(guard["pidfd"], 5.0):
            raise trace.ParentExitTimeout("Watchdog did not exit after verified cleanup")
    _, status = os.waitpid(guard["pid"], 0)
    return os.waitstatus_to_exitcode(status)


def result_evidence(directory, expected_cpu=6):
    evidence = {"candidate_pass": None, "break_us": BREAK_US}
    try:
        raw = json.loads((directory / "cyclictest.json").read_text())
        if not isinstance(raw, dict) or not isinstance(raw.get("thread"), dict):
            raise ValueError("Unexpected cyclictest JSON structure")
        threads = raw["thread"]
        if len(threads) != 1 or raw.get("resolution_in_ns", 0) != 0 or raw.get("return_code", 0) != 0:
            raise ValueError("Expected one successful cyclictest thread in microsecond units")
        data = next(iter(threads.values()))
        if not isinstance(data, dict):
            raise ValueError("Unexpected cyclictest thread structure")
        for key in ("cycles", "max", "cpu"):
            if isinstance(data[key], bool) or not isinstance(data[key], int) or data[key] < 0:
                raise ValueError(f"Invalid cyclictest {key}")
        if data["cycles"] == 0 or data["cpu"] != expected_cpu:
            raise ValueError("No samples or unexpected measurement CPU")
        evidence.update(cycles=data["cycles"], maximum_us=data["max"], cpu=data["cpu"])
        evidence["threshold_exceeded"] = data["max"] > BREAK_US
    except (OSError, ValueError, KeyError, TypeError) as error:
        evidence["result_error"] = str(error)
    try:
        text = (directory / "capture_trace.txt").read_text()
        evidence["threshold_markers"] = [line for line in text.splitlines() if "hit latency threshold" in line]
        evidence["threshold_marker_present"] = bool(evidence["threshold_markers"])
        if evidence.get("threshold_exceeded") and not evidence["threshold_markers"]:
            evidence["trace_error"] = "Latency exceeded 2000 us but the trace has no threshold marker"
    except OSError as error:
        evidence["trace_error"] = str(error)
    try:
        stderr = (directory / "stderr.txt").read_text()
        evidence["startup_trace_errors"] = [line for line in stderr.splitlines() if any(
            text in line.lower() for text in ("unable to open", "unable to write", "could not mount",
                                               "not found", "error mounting"))]
    except OSError as error:
        evidence["stderr_error"] = str(error)
    evidence["valid"] = not any(evidence.get(key) for key in (
        "result_error", "trace_error", "stderr_error", "startup_trace_errors"))
    return evidence


def run_capture(root, debug_root, args, directory, stop):
    report = {"started_utc": trace.utc_now(), "scope": "Attribution only; not FCI or scheduling acceptance",
              "robot_connected": False, "cpu": args.cpu, "priority": 80, "duration_limit_s": args.duration,
              "break_us": BREAK_US, "pm_qos_requested": args.pm_qos_zero, "pm_qos_acquired": False,
              "pm_qos_released": not args.pm_qos_zero, "candidate_pass": None,
              "trace_limitations": "CPU6-only loses remote-CPU wakeups; tracepoints add overhead; no stack capture"}
    with trace.experiment_lock():
        original = prepare(root, debug_root, args.cpu, directory)
        affinity = os.sched_getaffinity(0)
        auxiliary = affinity - {args.cpu}
        if args.cpu not in affinity or not auxiliary:
            raise RuntimeError("Need selected CPU and a housekeeping CPU in the current affinity")
        qos_fd = None
        launcher = None
        guard = None
        changes_started = False
        launcher_stopped = True
        restored = False
        try:
            if stop.requested():
                raise RuntimeError("Stop requested before capture")
            os.sched_setaffinity(0, auxiliary)
            report["command"] = command(args, directory, min(auxiliary))
            if args.pm_qos_zero:
                qos_fd = os.open("/dev/cpu_dma_latency", os.O_RDWR | os.O_CLOEXEC)
                if os.write(qos_fd, struct.pack("=i", 0)) != 4:
                    raise OSError("Partial PM QoS request")
                report["pm_qos_acquired"] = True
            launcher = start_launcher(report["command"], directory)
            launcher_stopped = False
            guard = start_watchdog(root, original, args, directory, launcher)
            if not guard["ready"]:
                raise RuntimeError("Watchdog readiness handshake failed")
            if stop.requested():
                raise RuntimeError("Stop requested before trace configuration")
            trace.write_json(directory / "report.json", report)
            if os.write(guard["control"], b"C") != 1:
                raise OSError("Watchdog did not accept configuration notification")
            changes_started = True
            configure(root, args.cpu)
            if stop.requested():
                raise RuntimeError("Stop requested before cyclictest was released")
            if os.write(launcher["gate"], b"G") != 1:
                raise OSError("Launcher gate failed")
            os.close(launcher["gate"])
            launcher["gate"] = None
            started = time.monotonic()
            next_status = started
            while not pid_exited(launcher["pidfd"], 0.25):
                now = time.monotonic()
                if stop.requested():
                    report["stop_reason"] = stop.reason
                    break
                if now - started >= args.duration + 15:
                    report["error"] = "cyclictest exceeded the duration plus 15 seconds"
                    break
                if now >= next_status:
                    trace.write_json(directory / "status.json", {"status": "running", "elapsed_s": now - started,
                                     "cyclictest_pid": launcher["pid"], "watchdog_pid": guard["pid"],
                                     "updated_utc": trace.utc_now()})
                    next_status = now + 5
            report["elapsed_s"] = time.monotonic() - started
            report["tracing_on_when_monitor_stopped"] = trace.read(root, "tracing_on")
        except BaseException as error:
            report["error"] = repr(error)
        finally:
            try:
                if launcher is not None:
                    if launcher["gate"] is not None:
                        os.close(launcher["gate"])
                        launcher["gate"] = None
                    try:
                        stop_launcher(launcher["pidfd"])
                        _, status = os.waitpid(launcher["pid"], 0)
                        report["cyclictest_exit_status"] = os.waitstatus_to_exitcode(status)
                        launcher_stopped = True
                    except BaseException as error:
                        report["launcher_stop_error"] = repr(error)
                if launcher_stopped:
                    if changes_started:
                        try:
                            report["capture"] = trace.save_capture(root, args.cpu, directory)
                        except BaseException as error:
                            report["capture_error"] = repr(error)
                        finally:
                            report["restoration"] = trace.restore(root, original)
                    else:
                        report["restoration"] = {"complete": True, "tracefs_modified": False}
                    restored = report["restoration"]["complete"]
                else:
                    report["restoration"] = {"complete": False, "reason": "Launcher is still alive"}
            finally:
                errors = report.setdefault("cleanup_errors", [])

                def close_descriptor(descriptor):
                    try:
                        os.close(descriptor)
                    except OSError as error:
                        errors.append(f"Close descriptor: {error}")

                try:
                    if qos_fd is not None:
                        close_descriptor(qos_fd)
                    if guard is not None:
                        if restored and launcher_stopped:
                            try:
                                if os.write(guard["control"], b"D") != 1:
                                    raise OSError("Partial watchdog acknowledgement")
                            except OSError as error:
                                errors.append(f"Watchdog acknowledgement: {error}")
                        close_descriptor(guard["control"])
                        if restored and launcher_stopped:
                            try:
                                report["watchdog_exit_status"] = wait_watchdog(guard)
                                report["pm_qos_released"] = True
                                if report["watchdog_exit_status"] != 0:
                                    report["watchdog_warning"] = "Guardian exited nonzero after parent verified cleanup"
                            except (OSError, RuntimeError) as error:
                                errors.append(f"Watchdog exit: {error}")
                        else:
                            report["watchdog_recovery_pending_parent_exit"] = True
                        close_descriptor(guard["pidfd"])
                    else:
                        report["pm_qos_released"] = launcher_stopped
                    if launcher is not None:
                        close_descriptor(launcher["pidfd"])
                finally:
                    try:
                        os.sched_setaffinity(0, affinity)
                    except OSError as error:
                        errors.append(f"Restore monitoring affinity: {error}")
            report["evidence"] = result_evidence(directory, args.cpu)
            report["evidence"]["trace_stopped_by_threshold_confirmed"] = bool(
                report["evidence"].get("threshold_exceeded")
                and report["evidence"].get("threshold_marker_present")
                and report.get("tracing_on_when_monitor_stopped") == "0")
            report["finished_utc"] = trace.utc_now()
            report["status"] = "cancelled" if stop.reason else "error" if (
                report.get("error") or not restored or report.get("cyclictest_exit_status", 1) != 0
                or report.get("cleanup_errors") or not report["evidence"]["valid"]
                or report.get("capture", {}).get("errors")) else "completed"
            trace.write_json(directory / "report.json", report)
            trace.write_json(directory / "status.json", {"status": report["status"], "finished_utc": report["finished_utc"]})
    return report


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--cpu", type=int, default=6)
    parser.add_argument("--duration", type=int, default=600)
    parser.add_argument("--pm-qos-zero", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if not 1 <= args.duration <= 600 or args.cpu not in os.sched_getaffinity(0):
        parser.error("Require duration 1..600 seconds and a CPU in the current affinity")
    if args.output:
        args.output = args.output.resolve()
        if ROOT / "runs" not in args.output.parents:
            parser.error("Output must be inside this repository's runs/")
    return args


def main(argv=None):
    args = parse_args(argv)
    if not args.run:
        print(json.dumps(inspect(TRACEFS, DEBUG_TRACEFS, args.cpu), indent=2))
        return 0
    if os.geteuid() != 0:
        raise SystemExit("--run requires root; no changes made")
    if not hasattr(os, "pidfd_open") or not hasattr(signal, "pidfd_send_signal"):
        raise SystemExit("pidfd support is required")
    if not os.path.isfile(CYCLICTEST) or not os.access(CYCLICTEST, os.X_OK):
        raise SystemExit("Existing /usr/bin/cyclictest required; this tool installs nothing")
    directory = args.output or ROOT / "runs/fr3_bottle" / ("cyclic-trace-" + uuid.uuid4().hex[:12])
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise SystemExit("Output must be new or empty")
    stop = trace.StopRequest(directory / "STOP")
    previous = {number: signal.signal(number, stop.signal) for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
    try:
        report = run_capture(TRACEFS, DEBUG_TRACEFS, args, directory, stop)
        print(json.dumps({"directory": str(directory), "status": report["status"],
                          "restored": report["restoration"]["complete"], "evidence": report["evidence"]}))
        return 0 if report["status"] == "completed" else 2
    except (OSError, RuntimeError, ValueError) as error:
        trace.write_json(directory / "failure.json", {"error": repr(error), "timestamp_utc": trace.utc_now()})
        print(str(error), file=sys.stderr)
        return 2
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)


if __name__ == "__main__":
    raise SystemExit(main())
