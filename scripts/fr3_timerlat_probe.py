#!/usr/bin/python3
"""Bounded, robot-independent kernel timerlat attribution capture.

Default is read-only inspection. --run requires root and an idle tracefs.
The capture defaults to FIFO95 kernel timerlat workers, not libfranka or
cyclictest. --priority changes only this capture's verified new worker.
IRQ stack capture is disabled unless --capture-stack is explicitly requested;
enabling it saves a stack on every timerlat IRQ and changes measured latency.
Trace configuration is restored; original buffer text is archived because
kernel ring-buffer contents cannot be restored by writing the text back.
An independent watchdog restores state if the controlling process dies.
"""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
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
TRACEFS = Path("/sys/kernel/tracing")
PROCFS = Path("/proc")
LOCK_PATH = "/run/lock/hilserl-fr3-latency.lock"
MAX_ARCHIVE_BYTES = 128 * 1024 * 1024
SCALARS = (
    "current_tracer", "tracing_on", "tracing_cpumask",
    "osnoise/cpus", "osnoise/timerlat_period_us", "osnoise/stop_tracing_us",
    "osnoise/stop_tracing_total_us", "osnoise/print_stack", "events/osnoise/enable",
)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def read(root, relative):
    return (root / relative).read_text().strip()


def write(root, relative, value):
    (root / relative).write_text(str(value).strip() + "\n")


def scalar_paths(cpu):
    return SCALARS + (f"per_cpu/cpu{cpu}/buffer_size_kb",)


def inspect_tracefs(root, cpu):
    """Read only; any incomplete/ambiguous preflight prevents capture."""
    result = {"timestamp_utc": utc_now(), "tracefs": str(root), "cpu": cpu,
              "conflicts": [], "errors": [], "values": {}}
    for name in scalar_paths(cpu) + ("available_tracers", "events/enable", "osnoise/options"):
        try:
            result["values"][name] = read(root, name)
        except (OSError, UnicodeError) as error:
            result["errors"].append(f"{name}: {error}")
    values = result["values"]
    if "timerlat" not in values.get("available_tracers", "").split():
        result["conflicts"].append("timerlat is not available")
    if values.get("current_tracer") != "nop":
        result["conflicts"].append("The top-level tracer is not nop")
    if values.get("events/enable") != "0":
        result["conflicts"].append("Top-level trace events are enabled or ambiguous")
    buffer_key = f"per_cpu/cpu{cpu}/buffer_size_kb"
    if not values.get(buffer_key, "").isdecimal():
        result["conflicts"].append("Non-numeric or lazily allocated buffer size; exact restoration is unsupported")
    for name in ("tracing_on", "osnoise/timerlat_period_us", "osnoise/stop_tracing_us",
                 "osnoise/stop_tracing_total_us", "osnoise/print_stack"):
        if not values.get(name, "").isdecimal():
            result["conflicts"].append(f"Non-numeric original control: {name}")
    options = set(values.get("osnoise/options", "").split())
    if "OSNOISE_WORKLOAD" not in options:
        result["conflicts"].append("OSNOISE_WORKLOAD must already be enabled")
    for flag in ("PANIC_ON_STOP", "OSNOISE_IRQ_DISABLE", "OSNOISE_PREEMPT_DISABLE"):
        if flag in options or "NO_" + flag not in options:
            result["conflicts"].append(f"{flag} must be explicitly disabled")
    try:
        instances = [path.name for path in (root / "instances").iterdir()]
        result["instances"] = instances
        if instances:
            result["conflicts"].append("Existing trace instances; will not take over their global configuration")
        triggers = []
        for path in (root / "events").glob("*/*/trigger"):
            content = path.read_text()
            if any(line.strip() and not line.lstrip().startswith("#") for line in content.splitlines()):
                triggers.append(str(path.relative_to(root)))
        result["active_triggers"] = triggers
        if triggers:
            result["conflicts"].append("Existing trace event triggers")
        filters = {}
        for path in (root / "events/osnoise").glob("*/filter"):
            value = path.read_text().strip()
            if value not in {"none", "0"}:
                filters[str(path.relative_to(root))] = value
        result["active_osnoise_filters"] = filters
        if filters:
            result["conflicts"].append("Existing osnoise filters would hide attribution events")
        for relative in ("options/stacktrace", "options/userstacktrace", "function_profile_enabled"):
            path = root / relative
            if path.exists() and path.read_text().strip() != "0":
                result["conflicts"].append(f"Unexpected additional tracing: {relative}")
    except (OSError, UnicodeError) as error:
        result["errors"].append(str(error))
    result["ready"] = not result["conflicts"] and not result["errors"]
    return result


def archive(source, destination):
    """Bounded streaming copy; overlarge original data aborts before mutation."""
    count = 0
    with source.open("rb") as reader, destination.open("xb") as writer:
        while True:
            chunk = reader.read(65536)
            if not chunk:
                break
            count += len(chunk)
            if count > MAX_ARCHIVE_BYTES:
                raise RuntimeError("Trace archive exceeds the 128 MiB limit")
            writer.write(chunk)
        writer.flush()
        os.fsync(writer.fileno())
    return count


def prepare(root, cpu, directory):
    check = inspect_tracefs(root, cpu)
    write_json(directory / "preflight.json", check)
    if not check["ready"]:
        raise RuntimeError("Tracefs is unavailable or in use; see preflight.json")
    snapshot = {key: check["values"][key] for key in scalar_paths(cpu)}
    write_json(directory / "original_config.json", snapshot)
    archive(root / "trace", directory / "original_trace.txt")
    if (root / "snapshot").exists():
        archive(root / "snapshot", directory / "original_snapshot.txt")
    # Recheck after archiving; the shared lock cannot lock out unrelated tools.
    repeated = inspect_tracefs(root, cpu)
    if not repeated["ready"] or any(repeated["values"].get(k) != v for k, v in snapshot.items()):
        raise RuntimeError("Tracefs changed during preflight; no configuration written")
    return snapshot


def equivalent(relative, actual, expected):
    if relative == "tracing_cpumask":
        return int(actual.replace(",", ""), 16) == int(expected.replace(",", ""), 16)
    return actual.strip() == expected.strip()


def restore(root, snapshot):
    """Attempt every restoration even when one control file rejects a write."""
    report = {"started_utc": utc_now(), "writes": [], "errors": [], "verified": {}}
    sequence = [("tracing_on", "0"), ("events/osnoise/enable", "0"), ("current_tracer", "nop")]
    sequence.extend((key, value) for key, value in snapshot.items()
                    if key not in {"tracing_on", "events/osnoise/enable", "current_tracer"})
    sequence.extend((key, snapshot[key]) for key in ("events/osnoise/enable", "current_tracer", "tracing_on"))
    for relative, value in sequence:
        try:
            write(root, relative, value)
            report["writes"].append(relative)
        except (OSError, ValueError) as error:
            report["errors"].append(f"{relative}: {error}")
    for relative, expected in snapshot.items():
        try:
            actual = read(root, relative)
            report["verified"][relative] = equivalent(relative, actual, expected)
            if not report["verified"][relative]:
                report["errors"].append(f"Readback mismatch: {relative}")
        except (OSError, ValueError, UnicodeError) as error:
            report["errors"].append(f"Readback {relative}: {error}")
    report["complete"] = not report["errors"]
    report["buffer_contents_restored"] = False
    report["buffer_note"] = "Original trace/snapshot text is archived; kernel buffer contents cannot be restored"
    report["finished_utc"] = utc_now()
    return report


def save_capture(root, cpu, directory, prefix="capture"):
    result = {"errors": []}
    try:
        write(root, "tracing_on", "0")
    except OSError as error:
        result["errors"].append(f"Stop trace: {error}")
    for source, target in (("trace", f"{prefix}_trace.txt"),
                           (f"per_cpu/cpu{cpu}/stats", f"{prefix}_stats.txt")):
        try:
            result[target] = archive(root / source, directory / target)
        except (OSError, RuntimeError) as error:
            result["errors"].append(f"Archive {source}: {error}")
    return result


@contextmanager
def experiment_lock():
    descriptor = os.open(LOCK_PATH, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another latency experiment holds the shared lock") from error
        yield descriptor
    finally:
        os.close(descriptor)


class StopRequest:
    def __init__(self, path):
        self.path = path
        self.reason = None

    def signal(self, number, _frame):
        self.reason = f"signal {number}"

    def requested(self):
        if self.path.exists():
            self.reason = "STOP file"
        return self.reason is not None


class ParentExitTimeout(RuntimeError):
    """The parent has not exited; concurrent restoration would be unsafe."""


def terminate_and_wait(pid_fd):
    try:
        signal.pidfd_send_signal(pid_fd, signal.SIGKILL)
    except ProcessLookupError:
        pass
    exited, _, _ = select.select([pid_fd], [], [], 10.0)
    if not exited:
        raise ParentExitTimeout("Controller did not exit within 10 s of SIGKILL; manual recovery required")


def start_watchdog(root, snapshot, cpu, directory, maximum_seconds, qos_fd):
    """Separate session, inherited lock/QoS; EOF means parent death.

    pidfd avoids signalling a reused PID. The watchdog owns no robot interfaces.
    Killing both processes or losing power cannot be recovered in software.
    """
    if not hasattr(os, "pidfd_open") or not hasattr(signal, "pidfd_send_signal"):
        raise RuntimeError("pidfd support is required for bounded watchdog recovery")
    pid_fd = os.pidfd_open(os.getpid())
    read_fd, write_fd = os.pipe2(os.O_CLOEXEC)
    try:
        child = os.fork()
    except BaseException:
        os.close(pid_fd)
        os.close(read_fd)
        os.close(write_fd)
        raise
    if child:
        os.close(read_fd)
        os.close(pid_fd)
        return child, write_fd
    # Child must never unwind the caller's context managers.
    try:
        os.close(write_fd)
        os.setsid()
        for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(number, signal.SIG_IGN)
        reason = watchdog_wait(read_fd, pid_fd, time.monotonic() + maximum_seconds)
        if reason == "normal cleanup acknowledged":
            try:
                write_json(directory / "watchdog.json", {"action": reason, "timestamp_utc": utc_now()})
            except (OSError, ValueError):
                # The parent already verified recovery. A reporting failure
                # must not terminate it or trigger another global restore.
                os._exit(2)
            os._exit(0)
        recovery = {"reason": reason, "capture": save_capture(root, cpu, directory, "watchdog")}
        recovery["restoration"] = restore(root, snapshot)
        if qos_fd is not None:
            os.close(qos_fd)
        recovery["pm_qos_descriptor_closed"] = True
        write_json(directory / "watchdog.json", recovery)
        os._exit(0 if recovery["restoration"]["complete"] else 2)
    except ParentExitTimeout as error:
        try:
            write_json(directory / "watchdog.json", {"error": str(error), "restoration": {"complete": False},
                       "manual_recovery_required": True,
                       "note": "No concurrent restore attempted while parent is alive; parent still owns lock/QoS"})
        finally:
            os._exit(3)
    except BaseException as error:
        # Recovery attempts must survive archive/report failures.
        try:
            terminate_and_wait(pid_fd)
            recovery = restore(root, snapshot)
            write_json(directory / "watchdog.json", {"error": repr(error), "restoration": recovery})
        except ParentExitTimeout as exit_error:
            write_json(directory / "watchdog.json", {"error": repr(error), "parent_exit_error": str(exit_error),
                       "restoration": {"complete": False}, "manual_recovery_required": True})
        finally:
            os._exit(2)


def watchdog_wait(read_fd, pid_fd, deadline):
    """Wait for clean acknowledgement or confirmed parent exit, then recover."""
    pipe_closed = False
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            terminate_and_wait(pid_fd)
            return "watchdog deadline; controller terminated"
        descriptor = pid_fd if pipe_closed else read_fd
        readable, _, _ = select.select([descriptor], [], [], min(remaining, 1.0))
        if readable:
            if pipe_closed:
                return "parent pipe closed"
            message = os.read(read_fd, 1)
            if message == b"D":
                return "normal cleanup acknowledged"
            # EOF can precede final process exit; retain the deadline while
            # waiting, including when parent cleanup failed and then hung.
            pipe_closed = True


def cpu_mask(cpu):
    hexadecimal = format(1 << cpu, "x")
    groups = []
    while hexadecimal:
        groups.append(hexadecimal[-8:])
        hexadecimal = hexadecimal[:-8]
    return ",".join(reversed(groups))


def find_worker_pids(cpu):
    """Find exact names only; no scheduling mutation or process-wide ps dump."""
    expected = f"timerlat/{cpu}"
    matches = []
    for path in PROCFS.glob("[0-9]*/comm"):
        try:
            if path.read_text().strip() == expected:
                matches.append(int(path.parent.name))
        except (FileNotFoundError, ProcessLookupError):
            continue
    return sorted(matches)


def worker_info(pid):
    path = PROCFS / str(pid)
    comm = (path / "comm").read_text().strip()
    stat = (path / "stat").read_text()
    # comm may contain parentheses; the final ')' precedes field 3 (state).
    fields = stat.rsplit(")", 1)[1].split()
    status = {}
    for line in (path / "status").read_text().splitlines():
        key, separator, value = line.partition(":")
        if separator:
            status[key] = value.strip()
    policy = os.sched_getscheduler(pid)
    return {"pid": pid, "comm": comm, "starttime_ticks": int(fields[19]),
            "kernel_thread": status.get("Kthread") == "1",
            "uid": int(status["Uid"].split()[0]),
            "affinity": sorted(os.sched_getaffinity(pid)),
            "policy": policy, "policy_name": "SCHED_FIFO" if policy == os.SCHED_FIFO else str(policy),
            "priority": os.sched_getparam(pid).sched_priority}


def validate_worker(info, cpu, priority):
    if (info["comm"] != f"timerlat/{cpu}" or not info["kernel_thread"] or info["uid"] != 0
            or info["affinity"] != [cpu] or info["policy"] != os.SCHED_FIFO
            or info["priority"] != priority):
        raise RuntimeError("New timerlat worker failed exact identity, affinity, or FIFO priority checks")


class WorkerHandle:
    def __init__(self, initial, cpu, priority):
        self.initial = initial
        self.cpu = cpu
        self.priority = priority
        self.pid_fd = os.pidfd_open(initial["pid"])
        self.modified = False

    def verify(self, priority):
        if select.select([self.pid_fd], [], [], 0)[0]:
            raise RuntimeError("The selected timerlat worker exited")
        actual = worker_info(self.initial["pid"])
        if actual["starttime_ticks"] != self.initial["starttime_ticks"]:
            raise RuntimeError("The selected timerlat worker identity changed")
        validate_worker(actual, self.cpu, priority)
        return actual

    def close(self):
        if self.pid_fd is not None:
            os.close(self.pid_fd)
            self.pid_fd = None


def prepare_worker(cpu, priority, stop=None, timeout=2.0):
    """Wait for this capture's newly created FIFO95 worker before any change."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if stop is not None and stop.requested():
            raise RuntimeError("Stop requested during timerlat worker setup")
        pids = find_worker_pids(cpu)
        if len(pids) > 1:
            raise RuntimeError("Multiple timerlat workers match the selected CPU")
        if pids:
            initial = worker_info(pids[0])
            # The new task can be visible before timerlat_main self-sets FIFO95.
            if initial["policy"] == os.SCHED_OTHER and initial["priority"] == 0:
                time.sleep(0.01)
                continue
            validate_worker(initial, cpu, 95)
            worker = WorkerHandle(initial, cpu, priority)
            try:
                worker.verify(95)
                if priority != 95:
                    os.sched_setscheduler(initial["pid"], os.SCHED_FIFO, os.sched_param(priority))
                    worker.modified = True
                worker.verify(priority)
                return worker
            except BaseException:
                worker.close()
                raise
        time.sleep(0.01)
    raise RuntimeError("Timed out waiting for a unique new FIFO95 timerlat worker")


def configure(root, args, stop=None):
    if find_worker_pids(args.cpu):
        raise RuntimeError("A timerlat worker already exists; no tracefs configuration written")
    for relative, value in (
        ("tracing_on", 0), ("osnoise/cpus", args.cpu),
        ("tracing_cpumask", cpu_mask(args.cpu)),
        ("osnoise/timerlat_period_us", 1000), ("osnoise/stop_tracing_us", 0),
        ("osnoise/stop_tracing_total_us", args.threshold_us),
        ("osnoise/print_stack", args.threshold_us if args.capture_stack else 0),
        (f"per_cpu/cpu{args.cpu}/buffer_size_kb", 4096),
        ("current_tracer", "timerlat"),
    ):
        write(root, relative, value)
    worker = prepare_worker(args.cpu, args.priority, stop)
    try:
        if read(root, "tracing_on") != "0":
            raise RuntimeError("Tracing unexpectedly enabled during worker setup")
        before = worker.verify(args.priority)
        if stop is not None and stop.requested():
            raise RuntimeError("Stop requested before tracing started")
        write(root, "events/osnoise/enable", 1)
        write(root, "tracing_on", 1)
        after = worker.verify(args.priority)
        return {"initial": worker.initial, "before_trace_on": before, "after_trace_on": after,
                "priority_modified": worker.modified,
                "cleanup": "Existing tracefs cleanup destroys this capture's worker; no old PID priority reset"}
    finally:
        worker.close()


def run_capture(root, args, directory, stop):
    """Called only after root validation; all hardware-independent."""
    report = {"started_utc": utc_now(), "cpu": args.cpu, "duration_limit_s": args.duration,
              "thread_threshold_us": args.threshold_us, "period_us": 1000,
              "requested_worker_priority": args.priority,
              "capture_stack_every_irq": args.capture_stack,
              "stack_capture_note": "With --capture-stack, Linux timerlat saves a stack on every timerlat IRQ; "
                                    "the threshold controls dumping, not saving. Saving overhead is included in "
                                    "IRQ execution and thread latency. Default disables stack saving, but timerlat "
                                    "and event tracing still have measurement overhead.",
              "robot_connected": False, "pm_qos_requested": args.pm_qos_zero,
              "pm_qos_acquired": False, "pm_qos_released": not args.pm_qos_zero}
    with experiment_lock():
        if stop.requested():
            raise RuntimeError("Stop requested before capture")
        original = prepare(root, args.cpu, directory)
        if stop.requested():
            raise RuntimeError("Stop requested during preflight; no trace configuration written")
        original_affinity = os.sched_getaffinity(0)
        auxiliary = original_affinity - {args.cpu}
        if not auxiliary or args.cpu not in original_affinity:
            raise RuntimeError("Need the selected CPU and at least one housekeeping CPU")
        qos_fd = None
        watchdog = None
        changes_started = False
        completed_restoration = False
        try:
            os.sched_setaffinity(0, auxiliary)
            if args.pm_qos_zero:
                qos_fd = os.open("/dev/cpu_dma_latency", os.O_RDWR | os.O_CLOEXEC)
                if os.write(qos_fd, struct.pack("=i", 0)) != 4:
                    raise OSError("Partial PM QoS request write")
                report["pm_qos_acquired"] = True
            watchdog = start_watchdog(root, original, args.cpu, directory, args.duration + 60, qos_fd)
            report["watchdog_pid"] = watchdog[0]
            write_json(directory / "report.json", report)
            if stop.requested():
                raise RuntimeError("Stop requested before tracing started")
            changes_started = True
            report["worker"] = configure(root, args, stop)
            actual_worker = report["worker"]["after_trace_on"]
            report["kernel_worker_policy"] = f"{actual_worker['policy_name']} {actual_worker['priority']} (verified)"
            report["capture_config"] = {key: read(root, key) for key in scalar_paths(args.cpu)}
            started = time.monotonic()
            while True:
                if stop.requested():
                    report["stop_reason"] = stop.reason
                    break
                if read(root, "tracing_on") == "0":
                    report["stop_reason"] = "kernel tracing stopped (threshold or external stop; inspect trace)"
                    break
                if time.monotonic() - started >= args.duration:
                    report["stop_reason"] = "duration complete"
                    break
                time.sleep(0.25)
            report["elapsed_s"] = time.monotonic() - started
        except BaseException as error:
            report["error"] = repr(error)
        finally:
            # Even saving evidence must not be able to skip restoration.
            if changes_started:
                try:
                    report["capture"] = save_capture(root, args.cpu, directory)
                except BaseException as error:
                    report["capture_error"] = repr(error)
                report["restoration"] = restore(root, original)
            else:
                report["restoration"] = {"complete": True, "tracefs_modified": False,
                                         "note": "Capture failed or stopped before its first tracefs write"}
            completed_restoration = report["restoration"]["complete"]
            if qos_fd is not None:
                os.close(qos_fd)
            if watchdog is not None:
                child, pipe_fd = watchdog
                if completed_restoration:
                    os.write(pipe_fd, b"D")
                os.close(pipe_fd)
                # If recovery failed, exit this function/process promptly; the
                # watchdog waits for parent death before attempting recovery.
                if completed_restoration:
                    _, status = os.waitpid(child, 0)
                    report["watchdog_exit_status"] = os.waitstatus_to_exitcode(status)
                    # Any confirmed process exit closes its inherited fd.
                    report["pm_qos_released"] = True
                    if report["watchdog_exit_status"] != 0:
                        report["watchdog_warning"] = "Watchdog exited abnormally after verified parent cleanup"
                else:
                    report["watchdog_recovery_pending_parent_exit"] = True
            else:
                report["pm_qos_released"] = True
            os.sched_setaffinity(0, original_affinity)
            report["finished_utc"] = utc_now()
            report["candidate_pass"] = None
            report["interpretation"] = "Attribution trace only; not a cyclictest or robot communication acceptance test. " \
                                       "Even equal FIFO priority does not make kernel timerlat and user-space cyclictest identical."
            write_json(directory / "report.json", report)
    return report


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Explicitly run as root after read-only preparation")
    parser.add_argument("--cpu", type=int, default=6)
    parser.add_argument("--duration", type=int, default=600, help="Bounded capture seconds, 1..1800")
    parser.add_argument("--threshold-us", type=int, default=100, help="Thread threshold, 1..100000 us")
    parser.add_argument("--priority", type=int, default=95,
                        help="Priority for this capture's new FIFO timerlat worker (1..95); default preserves kernel FIFO95")
    parser.add_argument("--capture-stack", action="store_true", help="Opt in to saving a stack on every timerlat "
                        "IRQ; dump at threshold. Adds overhead to the latency being measured")
    parser.add_argument("--pm-qos-zero", action="store_true", help="Hold PM QoS zero throughout capture and cleanup")
    parser.add_argument("--output", type=Path, help="New or empty directory under repository runs/; "
                        "precreate it as the normal user to allow creating STOP without root")
    args = parser.parse_args(argv)
    if not 0 <= args.cpu < (os.cpu_count() or 1):
        parser.error("CPU is outside the host CPU count")
    if not 1 <= args.duration <= 1800 or not 1 <= args.threshold_us <= 100000:
        parser.error("Invalid duration or threshold")
    if not 1 <= args.priority <= 95:
        parser.error("Worker priority must be in 1..95")
    return args


def prepare_output_directory(directory):
    """Preserve ownership of an existing empty directory for user STOP files."""
    directory = directory.resolve()
    runs = (ROOT / "runs").resolve()
    if directory == runs or not directory.is_relative_to(runs):
        raise ValueError("Output must be a child directory under repository runs/")
    if directory.exists():
        if not directory.is_dir() or any(directory.iterdir()):
            raise ValueError("Output must be a new or existing empty directory")
    else:
        directory.mkdir(parents=True, exist_ok=False)
    return directory


def main(argv=None):
    args = parse_args(argv)
    if not args.run:
        print(json.dumps(inspect_tracefs(TRACEFS, args.cpu), indent=2))
        return 0
    if os.geteuid() != 0:
        print("--run requires root; no tracefs changes made", file=sys.stderr)
        return 2
    if not hasattr(os, "pidfd_open") or not hasattr(signal, "pidfd_send_signal"):
        print("--run requires pidfd-capable Python; use /usr/bin/python3", file=sys.stderr)
        return 2
    directory = args.output or ROOT / "runs/fr3_bottle" / (
        f"timerlat-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:6]}")
    try:
        directory = prepare_output_directory(directory)
    except (OSError, ValueError) as error:
        print(str(error), file=sys.stderr)
        return 2
    stop = StopRequest(directory / "STOP")
    previous = {number: signal.signal(number, stop.signal)
                for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
    try:
        report = run_capture(TRACEFS, args, directory, stop)
        print(json.dumps({"directory": str(directory), "stop_reason": report.get("stop_reason"),
                          "error": report.get("error"), "restored": report["restoration"]["complete"]}))
        return 0 if not report.get("error") and report["restoration"]["complete"] else 2
    except (OSError, RuntimeError, ValueError) as error:
        write_json(directory / "failure.json", {"error": str(error), "timestamp_utc": utc_now()})
        print(str(error), file=sys.stderr)
        return 2
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)


if __name__ == "__main__":
    raise SystemExit(main())
