#!/usr/bin/python3
"""Temporary, robot-independent PM QoS A/B/A scheduling experiment.

Default: inspect only. Explicit --run as root executes three cyclictest groups.
Only /dev/cpu_dma_latency is written; closing its descriptor releases this
process's request. This does not modify power profiles, IRQs, NICs or robots.
"""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import platform
import re
import signal
import struct
import subprocess
import sys
import time
import uuid


ROOT = Path(__file__).resolve().parents[1]
CYCLICTEST = "/usr/bin/cyclictest"
HISTOGRAM_LIMIT_US = 10000
SCHEDULING_LIMIT_US = 100
FEEDBACK_REFERENCE_US = 2000
STAGES = (("baseline", False), ("pm_qos_zero", True), ("baseline_repeat", False))
LOCK_PATH = "/run/lock/hilserl-fr3-latency.lock"


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def read_text(path):
    try:
        return Path(path).read_text().strip()
    except (OSError, UnicodeError):
        return None


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def readonly_command(command):
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=5, check=False)
        return {"command": command, "returncode": result.returncode,
                "stdout": result.stdout, "stderr": result.stderr}
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"command": command, "error": str(error)}


def thermal_snapshot():
    """Sample one CPU temperature per approved driver, never firmware sensors.

    In particular, dell_smm temperature reads enter System Management Mode and
    can themselves delay scheduling. Do not enumerate thermal_zone temperatures
    or read arbitrary hwmon temperature/fan attributes during a latency test.
    """
    result = {}
    skipped = []
    for path in sorted(Path("/sys/class/hwmon").glob("hwmon*")):
        driver = read_text(path / "name")
        if driver not in {"coretemp", "k10temp"}:
            skipped.append({"path": str(path), "driver": driver,
                            "reason": "Not an approved CPU temperature driver; no sensor attributes read"})
            continue
        result[str(path)] = {"name": driver,
                             "raw_millidegrees_c": {"temp1_input": read_text(path / "temp1_input")}}
    return {"timestamp_utc": utc_now(), "sensors": result, "skipped_drivers": skipped,
            "sampling_policy": "Only coretemp/k10temp temp1_input; no thermal zones, other temperatures, or fans"}


def snapshot(cpu, interface=None):
    cpu_path = Path(f"/sys/devices/system/cpu/cpu{cpu}")
    idle = {}
    for state in sorted((cpu_path / "cpuidle").glob("state*")):
        idle[state.name] = {name: read_text(state / name)
                            for name in ("name", "desc", "disable", "latency", "usage", "time")}
    result = {
        "timestamp_utc": utc_now(), "kernel": platform.uname()._asdict(),
        "preempt_rt": read_text("/sys/kernel/realtime"), "cpu": cpu,
        "process_affinity": sorted(os.sched_getaffinity(0)),
        "cpufreq": {name: read_text(cpu_path / "cpufreq" / name) for name in (
            "scaling_driver", "scaling_governor", "energy_performance_preference",
            "scaling_cur_freq", "scaling_min_freq", "scaling_max_freq")},
        "cpuidle": idle, "thermal": thermal_snapshot(),
        "interrupts": read_text("/proc/interrupts"),
        "softirqs": read_text("/proc/softirqs"),
        "processes": readonly_command(["/usr/bin/ps", "-eLo", "pid,tid,psr,cls,rtprio,pcpu,comm"]),
    }
    if interface is not None:
        device = Path("/sys/class/net") / interface
        irq_paths = sorted((device / "device/msi_irqs").glob("*"))
        result["interface"] = {
            "name": interface,
            "attributes": {name: read_text(device / name) for name in (
                "operstate", "speed", "duplex", "mtu")},
            "irqs": {path.name: {name: read_text(Path("/proc/irq") / path.name / name)
                                for name in ("smp_affinity_list", "effective_affinity_list")}
                     for path in irq_paths},
        }
    return result


def nonnegative_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"Invalid {name}: expected a nonnegative integer")
    return value


def latency_summary(raw, duration_s, cpu):
    """Derive counts from histogram; overflow is never silently discarded."""
    threads = raw.get("thread", {})
    if len(threads) != 1 or raw.get("resolution_in_ns", 0) != 0:
        raise ValueError("Expected exactly one measurement thread with microsecond values")
    thread = next(iter(threads.values()))
    cycles = nonnegative_int(thread["cycles"], "cycles")
    maximum = nonnegative_int(thread["max"], "maximum")
    if cycles == 0 or thread.get("cpu") != cpu:
        raise ValueError("No samples, or measurement CPU differs from requested CPU")
    histogram = {}
    for key, value in thread["histogram"].items():
        if not re.fullmatch(r"[0-9]+", str(key)):
            raise ValueError("Unexpected histogram bucket")
        bucket = int(key)
        if not 0 <= bucket < HISTOGRAM_LIMIT_US or bucket in histogram:
            raise ValueError("Invalid or duplicate histogram bucket")
        histogram[bucket] = nonnegative_int(value, "histogram count")
        if value and bucket > maximum:
            raise ValueError("Histogram bucket exceeds reported maximum")
    histogram_cycles = sum(histogram.values())
    overflow = cycles - histogram_cycles
    if overflow < 0 or (overflow and maximum < HISTOGRAM_LIMIT_US):
        raise ValueError("Histogram counts are incomplete or inconsistent with maximum")
    if maximum >= HISTOGRAM_LIMIT_US and not overflow:
        raise ValueError("Maximum requires at least one histogram overflow sample")

    def percentile(probability):
        rank = math.ceil(probability * cycles)
        total = 0
        for bucket, count in sorted(histogram.items()):
            total += count
            if total >= rank:
                return {"value_us": bucket, "lower_bound_us": bucket,
                        "source": "nearest-rank integer-microsecond histogram"}
        return {"value_us": None, "lower_bound_us": HISTOGRAM_LIMIT_US,
                "source": "quantile falls in overflow; exact value unavailable"}

    counts = {str(limit): sum(count for bucket, count in histogram.items() if bucket > limit)
              + overflow for limit in (SCHEDULING_LIMIT_US, FEEDBACK_REFERENCE_US)}
    complete = cycles >= duration_s * 900
    return {
        "cycles": cycles, "maximum_us": maximum, "histogram_cycles": histogram_cycles,
        "overflow_cycles": overflow, "histogram_limit_exclusive_us": HISTOGRAM_LIMIT_US,
        "p99_9": percentile(0.999), "p99_99": percentile(0.9999),
        "count_exceeding_us": counts,
        "count_source": "JSON histogram buckets > threshold + cycles minus histogram sum; "
                        "overflow is >= 10000 us and therefore exceeds both thresholds",
        "enough_cycles": complete,
        "candidate_pass": complete and maximum <= SCHEDULING_LIMIT_US,
        "units": "us; the 2000 us count measures scheduler wakeup latency, not FCI feedback periods",
    }


@contextmanager
def qos_request(enabled, audit):
    audit.update(requested=enabled, acquired=False, released=not enabled)
    descriptor = None
    try:
        if enabled:
            descriptor = os.open("/dev/cpu_dma_latency", os.O_RDWR | os.O_CLOEXEC)
            request = struct.pack("=i", 0)
            if os.write(descriptor, request) != len(request):
                raise OSError("Partial PM QoS request write")
            audit.update(acquired=True, requested_latency_us=0, released=False)
        yield
    finally:
        if descriptor is not None:
            os.close(descriptor)
            audit["released"] = True


@contextmanager
def experiment_lock():
    descriptor = os.open(LOCK_PATH, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another latency probe holds the experiment lock") from error
        os.ftruncate(descriptor, 0)
        os.write(descriptor, (str(os.getpid()) + "\n").encode("ascii"))
        yield
    finally:
        # Do not unlink: keeping this inode prevents a second process bypassing the lock.
        os.close(descriptor)


@contextmanager
def monitor_affinity(cpu):
    original = os.sched_getaffinity(0)
    auxiliary = original - {cpu}
    if not auxiliary:
        raise ValueError("At least one additional CPU is required for the monitoring process")
    try:
        os.sched_setaffinity(0, auxiliary)
        yield {"original": sorted(original), "during_experiment": sorted(os.sched_getaffinity(0)),
               "measurement_cpu_excluded": True}
    finally:
        os.sched_setaffinity(0, original)


class StopRequest:
    def __init__(self, directory):
        self.directory = directory
        self.reason = None

    def signal(self, number, _frame):
        self.reason = f"signal {number}"

    def requested(self):
        if (self.directory / "STOP").exists():
            self.reason = "STOP file"
        return self.reason is not None


def cyclictest_command(args, directory):
    auxiliary_cpus = sorted(os.sched_getaffinity(0) - {args.cpu})
    main_affinity = [f"--mainaffinity={auxiliary_cpus[0]}"] if auxiliary_cpus else []
    return [CYCLICTEST, f"--duration={args.duration}s", f"--affinity={args.cpu}",
            "--threads=1", "--priority=80", "--policy=fifo", "--interval=1000",
            "--mlockall", "--default-system", "--quiet",
            f"--histogram={HISTOGRAM_LIMIT_US}",
            f"--histfile={directory / 'histogram.txt'}", f"--json={directory / 'cyclictest.json'}"] + main_affinity


def write_status(directory, stage, status, elapsed=0.0):
    write_json(directory / "status.json", {
        "updated_utc": utc_now(), "stage": stage, "status": status,
        "stage_elapsed_s": elapsed, "stage_plan": [name for name, _ in STAGES],
        "stage_number": next((i + 1 for i, (name, _) in enumerate(STAGES) if name == stage), None),
        "total_stages": len(STAGES),
    })


def stop_child(process):
    """Bounded shutdown; SIGINT lets cyclictest flush its final histogram."""
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGINT)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=3)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=3)


def run_stage(args, parent_directory, name, use_qos, stop):
    directory = parent_directory / name
    directory.mkdir()
    report = {"stage": name, "started_utc": utc_now(), "pm_qos": {},
              "duration_requested_s": args.duration, "status": "error", "candidate_pass": False,
              "raw_directory": str(directory), "command": cyclictest_command(args, directory)}
    process = None
    started = time.monotonic()
    write_status(parent_directory, name, "preparing")
    try:
        write_json(directory / "before.json", snapshot(args.cpu, args.interface))
        with qos_request(use_qos, report["pm_qos"]):
            if stop.requested():
                report.update(status="cancelled", stop_reason=stop.reason)
                return report
            with (directory / "stdout.txt").open("w") as stdout, \
                    (directory / "stderr.txt").open("w") as stderr, \
                    (directory / "thermal.jsonl").open("w") as temperatures:
                process = subprocess.Popen(report["command"], stdout=stdout, stderr=stderr,
                                           start_new_session=True, close_fds=True)
                measure_started = time.monotonic()
                next_temperature = measure_started
                next_status = measure_started
                try:
                    while process.poll() is None:
                        now = time.monotonic()
                        if stop.requested():
                            report.update(status="cancelled", stop_reason=stop.reason)
                            break
                        if now - measure_started > args.duration + 15:
                            report.update(error="cyclictest exceeded duration plus 15 seconds")
                            break
                        if now >= next_status:
                            write_status(parent_directory, name, "running", now - measure_started)
                            next_status = now + 5
                        if now >= next_temperature:
                            temperatures.write(json.dumps(thermal_snapshot()) + "\n")
                            temperatures.flush()
                            next_temperature = now + 30
                        time.sleep(0.25)
                finally:
                    stop_child(process)
                report["measurement_elapsed_s"] = time.monotonic() - measure_started
                report["returncode"] = process.returncode
                if report["status"] == "error" and not report.get("error") and process.returncode == 0:
                    report["status"] = "completed"
                raw = json.loads((directory / "cyclictest.json").read_text())
                report["latency"] = latency_summary(raw, args.duration, args.cpu)
                report["candidate_pass"] = bool(
                    report["status"] == "completed" and report["latency"]["candidate_pass"]
                    and read_text("/sys/kernel/realtime") == "1")
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as error:
        report["error"] = str(error)
        if report["status"] != "cancelled":
            report["status"] = "error"
    finally:
        if process is not None:
            stop_child(process)
        report["elapsed_s"] = time.monotonic() - started
        write_json(directory / "after.json", snapshot(args.cpu, args.interface))
        write_json(directory / "report.json", report)
        write_status(parent_directory, name, report["status"], report["elapsed_s"])
    return report


def run_experiment(args, directory):
    stop = StopRequest(directory)
    previous_handlers = {number: signal.getsignal(number) for number in (signal.SIGINT, signal.SIGTERM)}
    report = {
        "created_utc": utc_now(), "scope": "Scheduling diagnostic only; does not certify FCI or authorize motion",
        "motion_sent": False, "robot_connection_attempted": False,
        "persistent_configuration_changed": False, "cpu": args.cpu,
        "monitor_affinity": getattr(args, "monitor_affinity", None),
        "exclusive_lock": LOCK_PATH,
        "duration_per_stage_s": args.duration, "stages": [],
        "comparison_completed": False, "candidate_pass": False, "status": "running",
        "scheduling_limit_us": SCHEDULING_LIMIT_US, "feedback_reference_us": FEEDBACK_REFERENCE_US,
        "stop_file": str(directory / "STOP"), "raw_directory": str(directory),
        "only_temporary_change": "PM QoS latency=0 descriptor held during middle group only; system-wide request",
    }
    try:
        for number in previous_handlers:
            signal.signal(number, stop.signal)
        for name, use_qos in STAGES:
            if stop.requested():
                break
            print(json.dumps({"starting": name, "directory": str(directory / name)}), flush=True)
            stage = run_stage(args, directory, name, use_qos, stop)
            report["stages"].append(stage)
            write_json(directory / "summary.json", report)
            if stage["status"] != "completed" or stage.get("error"):
                break
        report["comparison_completed"] = len(report["stages"]) == len(STAGES) and all(
            stage["status"] == "completed" and not stage.get("error") for stage in report["stages"])
        report["candidate_pass"] = bool(report["comparison_completed"] and report["stages"][1]["candidate_pass"])
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        report["error"] = str(error)
    finally:
        try:
            report["stop_reason"] = stop.reason
            report["finished_utc"] = utc_now()
            report["qos_released"] = all(stage["pm_qos"].get("released", False) for stage in report["stages"])
            report["status"] = "completed" if report["comparison_completed"] else "cancelled" if stop.reason else "error"
            write_json(directory / "summary.json", report)
            write_status(directory, None, report["status"])
        finally:
            for number, previous in previous_handlers.items():
                signal.signal(number, previous)
    return report


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--run", action="store_true", help="Root-only temporary A/B/A experiment")
    modes.add_argument("--inspect", "--dry-run", action="store_true", help="Read-only inspection (default)")
    parser.add_argument("--cpu", type=int, default=6)
    parser.add_argument("--duration", type=int, default=600, help="Seconds PER group (default 600; minimum 2)")
    parser.add_argument("--interface", help="Optional interface for read-only IRQ and link snapshots")
    parser.add_argument("--output", type=Path, help="New or empty output directory inside this repository's runs/")
    args = parser.parse_args(argv)
    if not 2 <= args.duration <= 1800:
        parser.error("duration must be 2..1800 seconds per group")
    if args.cpu not in os.sched_getaffinity(0):
        parser.error("CPU must be available in this process's affinity set")
    if args.interface and (not re.fullmatch(r"[A-Za-z0-9_.:-]{1,15}", args.interface)
                           or not (Path("/sys/class/net") / args.interface).exists()):
        parser.error("interface must name an existing local interface")
    if args.output is not None:
        args.output = args.output.resolve()
        if ROOT / "runs" not in args.output.parents:
            parser.error("output must be inside this repository's runs/")
    return args


def prepare_output(directory):
    if directory.exists():
        if not directory.is_dir() or any(directory.iterdir()):
            raise ValueError("Output must be a new or empty directory; existing evidence is never overwritten")
    else:
        directory.mkdir(parents=True, exist_ok=False)


def main(argv=None):
    args = parse_args(argv)
    if not args.run:
        report = {"mode": "inspect", "system_changes": False, "snapshot": snapshot(args.cpu, args.interface),
                  "duration_per_group_s": args.duration, "stages": [name for name, _ in STAGES],
                  "planned_command": cyclictest_command(args, Path("STAGE_OUTPUT")),
                  "warning": "PM QoS is system-wide while held. No robot is accessed. "
                             "Passing this test is not FCI certification."}
        if args.output:
            prepare_output(args.output)
            write_json(args.output / "inspection.json", report)
            print(json.dumps({"inspection": str(args.output / "inspection.json"), "system_changes": False}))
        else:
            print(json.dumps(report, indent=2))
        return 0
    if os.geteuid() != 0:
        raise SystemExit("--run requires root; no experiment was started")
    if not os.path.isfile(CYCLICTEST) or not os.access(CYCLICTEST, os.X_OK):
        raise SystemExit("/usr/bin/cyclictest is not available; this tool never installs software")
    directory = args.output or ROOT / "runs/fr3_bottle" / (
        "latency-probe-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-") + uuid.uuid4().hex[:6])
    with experiment_lock(), monitor_affinity(args.cpu) as affinity:
        args.monitor_affinity = affinity
        prepare_output(directory)
        print(json.dumps({"output": str(directory), "stop_file": str(directory / "STOP")}), flush=True)
        report = run_experiment(args, directory)
    print(json.dumps({"summary": str(directory / "summary.json"),
                      "comparison_completed": report["comparison_completed"],
                      "candidate_pass": report["candidate_pass"], "qos_released": report["qos_released"]}))
    return 0 if report["comparison_completed"] else 1


if __name__ == "__main__":
    sys.exit(main())
