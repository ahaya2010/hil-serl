#!/usr/bin/python3
"""Temporary e1000e coalesce A/B/A experiment using measured ICMP RTT.

Default inspect is read-only. Explicit --run requires root, an interface and
FR3_ROBOT_HOST (numeric IPv4) in the environment. No robot control API is used.
EEE, link negotiation, IRQs and power profiles are never changed. Optional PM
QoS is held continuously across all stages and released on process exit.
"""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import ipaddress
import json
import math
import os
from pathlib import Path
import re
import signal
import struct
import subprocess
import sys
import time
import uuid


ROOT = Path(__file__).resolve().parents[1]
LOCK_PATH = "/run/lock/hilserl-fr3-latency.lock"
ETHTOOL = "/usr/sbin/ethtool"
PING = "/usr/bin/ping"
IP = "/usr/sbin/ip"
TASKSET = "/usr/bin/taskset"
INTERVAL_S = 0.01
STAGES = (("baseline", None), ("coalesce_off", 0), ("baseline_repeat", None))


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temporary.open("w") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def read_text(path):
    try:
        return Path(path).read_text().strip()
    except (OSError, UnicodeError):
        return None


def command(argv):
    result = subprocess.run(argv, capture_output=True, text=True, timeout=5,
                            check=False, env={**os.environ, "LC_ALL": "C"})
    return {"returncode": result.returncode, "stdout": result.stdout,
            "stderr": result.stderr}


def checked(argv):
    result = command(argv)
    if result["returncode"]:
        # Commands here contain only a local interface, never the robot address.
        raise RuntimeError(f"Command failed: {argv[0]} {argv[1]}: {result['stderr'].strip()}")
    return result["stdout"]


def parse_coalesce(text):
    matches = re.findall(r"^rx-usecs:\s*([0-9]+)\s*$", text, re.MULTILINE)
    if len(matches) != 1:
        raise ValueError("Expected exactly one numeric rx-usecs field")
    return int(matches[0])


def parse_driver(text):
    matches = re.findall(r"^driver:\s*(\S+)\s*$", text, re.MULTILINE)
    if len(matches) != 1:
        raise ValueError("Expected exactly one driver field")
    return matches[0]


def current_coalesce(interface):
    return parse_coalesce(checked([ETHTOOL, "--show-coalesce", interface]))


def set_coalesce(interface, value):
    checked([ETHTOOL, "--coalesce", interface, "rx-usecs", str(value)])
    actual = current_coalesce(interface)
    if actual != value:
        raise RuntimeError(f"Coalesce readback mismatch: expected {value}, found {actual}")


def restore_coalesce(interface, original):
    report = {"attempted_utc": utc_now(), "original_rx_usecs": original,
              "verified": False}
    try:
        # Do not unnecessarily mutate an already restored setting.
        if current_coalesce(interface) != original:
            set_coalesce(interface, original)
        report["readback_rx_usecs"] = current_coalesce(interface)
        report["verified"] = report["readback_rx_usecs"] == original
    except Exception as error:
        report["error"] = str(error)
    report["finished_utc"] = utc_now()
    return report


def snapshot(interface):
    base = Path("/sys/class/net") / interface
    irqs = {p.name: {field: read_text(Path("/proc/irq") / p.name / field)
                     for field in ("smp_affinity_list", "effective_affinity_list")}
            for p in sorted((base / "device/msi_irqs").glob("*"))}
    irq_ids = set(irqs)
    interrupt_lines = (read_text("/proc/interrupts") or "").splitlines()
    return {
        "observed_utc": utc_now(), "interface": interface,
        "link": {field: read_text(base / field) for field in (
            "operstate", "carrier", "speed", "duplex", "mtu")},
        "irq_affinity": irqs,
        "irq_counters": [line for line in interrupt_lines
                         if line.split(":", 1)[0].strip() in irq_ids],
        "nic_statistics": command([ETHTOOL, "--statistics", interface]),
        "coalesce": command([ETHTOOL, "--show-coalesce", interface]),
        "eee": command([ETHTOOL, "--show-eee", interface]),
        "driver": command([ETHTOOL, "--driver", interface]),
    }


def assert_link(snapshot_data):
    link = snapshot_data["link"]
    if (link.get("carrier"), link.get("speed"), link.get("duplex")) != ("1", "1000", "full"):
        raise RuntimeError("Requires a stable 1000 Mb/s full-duplex link")


def numeric_host():
    value = os.environ.get("FR3_ROBOT_HOST", "")
    try:
        address = ipaddress.IPv4Address(value)
    except ipaddress.AddressValueError as error:
        raise ValueError("FR3_ROBOT_HOST must contain a numeric IPv4 address") from error
    if address.is_multicast or address.is_unspecified or address.is_loopback or int(address) == 0xffffffff:
        raise ValueError("FR3_ROBOT_HOST must be a unicast non-loopback address")
    return str(address)


def check_route(host, interface):
    result = command([IP, "-j", "route", "get", host])
    if result["returncode"]:
        raise RuntimeError("Cannot resolve the configured robot route")
    routes = json.loads(result["stdout"])
    if len(routes) != 1 or routes[0].get("dev") != interface or "gateway" in routes[0]:
        raise RuntimeError("Robot route must use the supplied interface without a gateway")


@contextmanager
def experiment_lock():
    descriptor = os.open(LOCK_PATH, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another latency experiment holds the shared lock") from error
        os.ftruncate(descriptor, 0)
        os.write(descriptor, f"{os.getpid()}\n".encode("ascii"))
        # A forked watchdog inherits this open file description and keeps the
        # lock until recovery finishes, including when the parent is killed.
        yield
    finally:
        os.close(descriptor)  # Never unlink a flock file.


@contextmanager
def qos_request(enabled, audit):
    descriptor = None
    audit.update(requested=enabled, acquired=False, released=not enabled)
    try:
        if enabled:
            descriptor = os.open("/dev/cpu_dma_latency", os.O_RDWR | os.O_CLOEXEC)
            if os.write(descriptor, struct.pack("=i", 0)) != 4:
                raise OSError("Short PM QoS request write")
            audit.update(acquired=True, released=False, requested_latency_us=0)
        yield
    finally:
        if descriptor is not None:
            os.close(descriptor)
            audit["released"] = True


class RestoreWatchdog:
    """Independent session; pipe EOF restores after parent death, even SIGKILL.

    Fork BEFORE acquiring a PM QoS request and before spawning ping. A ping
    child closes all pipe/lock descriptors. The watchdog owns no robot socket.
    It survives terminal signals but not reboot, power loss or a direct kill.
    Before ping starts, its bounded lifetime is registered through the pipe.
    After parent death the shared lock stays held until that deadline, so an
    orphan ping cannot overlap a later probe using the same lock.
    """

    def __init__(self, interface, original, directory):
        self.read_fd, self.write_fd = os.pipe2(os.O_CLOEXEC)
        self.directory = directory
        self.pending_ping_deadline = None
        try:
            self.pid = os.fork()
        except BaseException:
            os.close(self.read_fd)
            os.close(self.write_fd)
            raise
        if self.pid == 0:
            os.close(self.write_fd)
            try:
                os.setsid()
                for number in (signal.SIGINT, signal.SIGHUP, signal.SIGTERM):
                    signal.signal(number, signal.SIG_IGN)
                token = b""
                while len(token) < 16384:
                    piece = os.read(self.read_fd, 16384 - len(token))
                    if not piece:
                        break
                    token += piece
                events = token.decode("ascii").splitlines()
                ping_deadline = None
                for event in events:
                    if event.startswith("ping-until:"):
                        ping_deadline = float(event.split(":", 1)[1])
                    elif event == "ping-finished":
                        ping_deadline = None
                if events and events[-1] == "restored-and-verified" and ping_deadline is None:
                    result = {"disarmed": True, "observed_utc": utc_now()}
                else:
                    result = {"disarmed": False, "reason": "parent pipe closed without verified restoration",
                              "recovery": restore_coalesce(interface, original)}
                write_json(directory / "watchdog.json", result)
                if not result["disarmed"]:
                    # No guessed packet timestamps: this is a separately
                    # labelled conservative lifetime bound registered before
                    # spawning the subprocess, not a measurement.
                    if ping_deadline is not None and not math.isfinite(ping_deadline):
                        raise ValueError("Invalid watchdog lifetime bound")
                    while True:
                        remaining = max(0.0, (ping_deadline or 0.0) - time.monotonic())
                        write_json(directory / "status.json", {
                            "stage": "watchdog_recovery", "observed_utc": utc_now(),
                            "restoration_verified": result["recovery"]["verified"],
                            "comparison_completed": False,
                            "lock_retained_for_possible_orphan_ping_s": remaining,
                            "note": "Parent disconnected; shared lock retained through pre-registered ping lifetime"})
                        if remaining == 0:
                            break
                        time.sleep(min(5.0, remaining))
                    result["orphan_ping_lifetime_bound_expired"] = ping_deadline is not None
                    result["finished_utc"] = utc_now()
                    write_json(directory / "watchdog.json", result)
                os._exit(0 if result.get("disarmed") or result["recovery"]["verified"] else 1)
            except BaseException:
                os._exit(2)
        os.close(self.read_fd)

    def send_event(self, event):
        value = (event + "\n").encode("ascii")
        if os.write(self.write_fd, value) != len(value):
            raise OSError("Short watchdog event write")

    def prepare_ping(self, maximum_lifetime_s):
        self.pending_ping_deadline = time.monotonic() + maximum_lifetime_s
        self.send_event(f"ping-until:{self.pending_ping_deadline}")

    def ping_finished(self):
        self.send_event("ping-finished")
        self.pending_ping_deadline = None

    def finish(self, restored):
        try:
            if restored and self.pending_ping_deadline is None:
                self.send_event("restored-and-verified")
        except BrokenPipeError:
            pass
        finally:
            os.close(self.write_fd)
        deadline = time.monotonic() + 25
        while time.monotonic() < deadline:
            child, status = os.waitpid(self.pid, os.WNOHANG)
            if child:
                return {"pid": self.pid, "exit_code": os.waitstatus_to_exitcode(status),
                        "finished": True}
            time.sleep(0.1)
        # Leave a recovering watchdog alive with its inherited lock.
        return {"pid": self.pid, "finished": False,
                "error": "Watchdog recovery still pending; do not start another experiment"}


class StopRequest:
    def __init__(self, directory):
        self.directory = directory
        self.signal_number = None
        self.handlers = {}

    def receive(self, number, _frame):
        self.signal_number = number

    def __enter__(self):
        for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            self.handlers[number] = signal.signal(number, self.receive)
        return self

    def __exit__(self, *_):
        for number, handler in self.handlers.items():
            signal.signal(number, handler)

    def requested(self):
        return self.signal_number is not None or (self.directory / "STOP").exists()


def percentile(sorted_values, probability):
    # Nearest rank on exact, nonduplicate RTT observations.
    return sorted_values[max(0, math.ceil(probability * len(sorted_values)) - 1)] if sorted_values else None


def parse_ping(text):
    samples = []
    duplicate_samples = 0
    censored = []
    seen = set()
    summary = None
    times = []
    malformed_rtt_lines = 0
    reply = re.compile(r"icmp_seq=(\d+).*?time([=<])([0-9]+(?:\.[0-9]+)?)\s*ms")
    for line in text.splitlines():
        match = reply.search(line)
        if match:
            sequence, comparator, value = int(match[1]), match[2], float(match[3])
            timestamp = re.match(r"\[([0-9]+\.[0-9]+)\]", line)
            observed = timestamp[1] if timestamp else None
            duplicate = "DUP!" in line or sequence in seen
            if duplicate:
                duplicate_samples += 1
                continue
            seen.add(sequence)
            if comparator == "<":
                censored.append({"sequence": sequence, "upper_bound_ms": value,
                                 "observed_unix_timestamp": observed})
                continue
            samples.append(value)
            times.append({"sequence": sequence, "rtt_ms": value,
                          "observed_unix_timestamp": observed})
        elif "icmp_seq=" in line and "time=" in line:
            malformed_rtt_lines += 1
        match = re.search(r"(\d+) packets transmitted, (\d+) (?:packets )?received,.*?([0-9]+(?:\.[0-9]+)?)% packet loss", line)
        if match:
            if summary is not None:
                raise ValueError("Multiple ping transmission summaries")
            duplicates = re.search(r"\+(\d+) duplicates", line)
            summary = {"transmitted": int(match[1]), "received": int(match[2]),
                       "loss_percent_reported": float(match[3]),
                       "duplicates_reported": int(duplicates[1]) if duplicates else 0}
    samples.sort()
    result = {"transmission_summary": summary, "unique_reply_sequences": len(seen),
              "exact_rtt_samples": len(samples), "duplicate_reply_lines": duplicate_samples,
              "censored_rtt_samples": censored, "malformed_rtt_lines": malformed_rtt_lines,
              "rtt_ms": {key: percentile(samples, value) for key, value in (
                  ("p50", .5), ("p95", .95), ("p99", .99), ("p99_9", .999), ("max", 1))},
              "counts_strictly_above_ms": {str(limit): sum(value > limit for value in samples)
                                            for limit in (1, 2)},
              "spikes": [item for item in times if item["rtt_ms"] > 1],
              "timestamp_policy": "Only timestamps printed by ping -D; absent values remain null",
              "quantile_method": "nearest rank; exact nonduplicate replies only"}
    result["complete_rtt_parse"] = bool(
        summary and summary["transmitted"] >= summary["received"] == len(seen)
        and not censored and not malformed_rtt_lines
        and summary["duplicates_reported"] == duplicate_samples)
    if summary and summary["transmitted"]:
        result["loss_percent_computed"] = 100 * (summary["transmitted"] - summary["received"]) / summary["transmitted"]
    return result


def ping_command(args, host):
    return [TASKSET, "-c", str(args.cpu), PING, "-4", "-n", "-D", "-O", "-I", args.interface,
            "-i", str(INTERVAL_S), "-s", "56", "-c", str(args.duration * 100), "-W", "1",
            "-w", str(args.duration + 10), host]


def stop_child(process):
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGINT)  # ping emits its real summary on SIGINT.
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


def run_stage(args, host, directory, name, value, stop, watchdog):
    report = {"stage": name, "rx_usecs": value, "started_utc": utc_now(),
              "interrupted": False, "duration_target_s": args.duration}
    report["before"] = snapshot(args.interface)
    assert_link(report["before"])
    if current_coalesce(args.interface) != value:
        raise RuntimeError("Coalesce changed unexpectedly before stage")
    log_path = directory / (name + ".ping.log")
    start = time.monotonic()
    process = None
    try:
        watchdog.prepare_ping(args.duration + 20)
        with log_path.open("w") as stream:
            process = subprocess.Popen(ping_command(args, host), stdout=stream, stderr=subprocess.STDOUT,
                                       start_new_session=True, close_fds=True,
                                       env={**os.environ, "LC_ALL": "C"})
            report["pid"] = process.pid
            last_status = 0.0
            while process.poll() is None:
                if stop.requested() or time.monotonic() - start > args.duration + 20:
                    report["interrupted"] = True
                    report["stop_reason"] = "stop requested" if stop.requested() else "bounded stage timeout"
                    stop_child(process)
                    break
                elapsed = time.monotonic() - start
                if elapsed - last_status >= 5:
                    write_json(directory / "status.json", {
                        "stage": name, "rx_usecs": value, "observed_utc": utc_now(),
                        "elapsed_monotonic_s": elapsed, "duration_target_s": args.duration,
                        "pid": process.pid, "stop_file": str(directory / "STOP")})
                    last_status = elapsed
                time.sleep(0.2)
            report["returncode"] = process.wait(timeout=3)
    finally:
        if process is not None:
            stop_child(process)
        watchdog.ping_finished()
        report["elapsed_monotonic_s"] = time.monotonic() - start
        report["finished_utc"] = utc_now()
        report["after"] = snapshot(args.interface)
        report["measurement"] = parse_ping(log_path.read_text() if log_path.exists() else "")
        before, after = report["before"], report["after"]
        report["settings_stable_at_boundaries"] = all(before[key] == after[key] for key in (
            "link", "irq_affinity", "coalesce", "eee"))
        measurement = report["measurement"]
        transmission = measurement["transmission_summary"] or {}
        report["stage_complete"] = bool(
            not report["interrupted"] and report.get("returncode") in (0, 1)
            and measurement["complete_rtt_parse"]
            and transmission.get("transmitted") == args.duration * 100
            and report["elapsed_monotonic_s"] >= args.duration * .95
            and report["settings_stable_at_boundaries"])
        write_json(directory / (name + ".json"), report)
    return report


def prepare_output(directory):
    if directory.exists():
        if not directory.is_dir() or any(directory.iterdir()):
            raise ValueError("Output must be a new or empty directory")
    else:
        directory.mkdir(parents=True, exist_ok=False)


def run_experiment(args, host, directory):
    original = current_coalesce(args.interface)
    if original != 3:
        raise ValueError("This controlled comparison requires initial e1000e rx-usecs=3")
    report = {"started_utc": utc_now(), "interface": args.interface,
              "original_rx_usecs": original, "stages": [], "pm_qos": {},
              "comparison_completed": False, "robot_control_used": False,
              "eee_modified": False, "exclusive_lock": LOCK_PATH,
              "limitations": ["ICMP RTT includes both hosts and the round trip; not one-way link latency.",
                              "100 Hz ICMP does not certify 1 kHz FCI or the 2 ms feedback guard.",
                              "Boundary snapshots cannot exclude transient settings changes mid-stage.",
                              "No movement, load, camera or robot API test is performed."]}
    watchdog = RestoreWatchdog(args.interface, original, directory)
    # Watchdog was forked before PM QoS so it cannot accidentally retain QoS.
    with StopRequest(directory) as stop:
        try:
            with qos_request(args.pm_qos_zero, report["pm_qos"]):
                expected_before = original
                invariant_reference = None
                for name, requested in STAGES:
                    if stop.requested():
                        raise InterruptedError("Stop requested before next stage")
                    value = original if requested is None else requested
                    if current_coalesce(args.interface) != expected_before:
                        raise RuntimeError("Coalesce was changed outside this experiment between stages")
                    if expected_before != value:
                        set_coalesce(args.interface, value)
                    expected_before = value
                    write_json(directory / "status.json", {"stage": name, "rx_usecs": value,
                               "observed_utc": utc_now(), "stop_file": str(directory / "STOP")})
                    result = run_stage(args, host, directory, name, value, stop, watchdog)
                    invariant_keys = ("link", "irq_affinity", "eee", "driver")
                    invariants = {key: result["before"][key] for key in invariant_keys}
                    if invariant_reference is None:
                        invariant_reference = invariants
                    result["invariants_match_first_stage"] = invariants == invariant_reference
                    if not result["invariants_match_first_stage"]:
                        result["stage_complete"] = False
                    write_json(directory / (name + ".json"), result)
                    report["stages"].append(result)
                    write_json(directory / "summary.json", report)
                    if not result["stage_complete"]:
                        raise RuntimeError(f"Stage {name} incomplete or settings changed; restoring")
                report["comparison_completed"] = True
        except Exception as error:
            report["error"] = str(error)
        finally:
            report["restoration"] = restore_coalesce(args.interface, original)
            report["watchdog"] = watchdog.finish(report["restoration"]["verified"])
            report["finished_utc"] = utc_now()
            report["signal_received"] = stop.signal_number
            report["comparison_completed"] = bool(report["comparison_completed"]
                and report["restoration"]["verified"] and report["watchdog"].get("exit_code") == 0)
            write_json(directory / "summary.json", report)
            write_json(directory / "status.json", {"stage": "finished", "observed_utc": utc_now(),
                       "comparison_completed": report["comparison_completed"],
                       "restoration_verified": report["restoration"]["verified"]})
    return report


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Explicitly run temporary coalesce experiment as root")
    parser.add_argument("--interface", required=True)
    parser.add_argument("--cpu", type=int, default=6)
    parser.add_argument("--duration", type=int, default=600, help="Seconds per stage, 60 to 600")
    parser.add_argument("--pm-qos-zero", action="store_true", help="Hold zero-latency PM QoS across ALL stages")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9_.:-]{1,15}", args.interface):
        parser.error("Invalid local interface name")
    if not (Path("/sys/class/net") / args.interface).is_dir():
        parser.error("Interface does not exist")
    if not 60 <= args.duration <= 600:
        parser.error("duration must be between 60 and 600 seconds (no ICMP sequence wrap)")
    if args.cpu not in os.sched_getaffinity(0):
        parser.error("CPU must be in the current process affinity set")
    if args.output is not None:
        args.output = args.output.resolve()
        if ROOT / "runs" not in args.output.parents:
            parser.error("Output must be under this repository's ignored runs/")
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.run and os.geteuid() != 0:
        raise SystemExit("--run requires root; nothing was changed")
    driver = parse_driver(checked([ETHTOOL, "--driver", args.interface]))
    if driver != "e1000e":
        raise SystemExit("This probe only supports e1000e coalesce semantics")
    if not args.run:
        report = {"mode": "inspect", "system_changes": False, "snapshot": snapshot(args.interface),
                  "stages": [name for name, _ in STAGES], "duration_per_stage_s": args.duration,
                  "planned_pm_qos_zero": args.pm_qos_zero, "robot_contacted": False}
        if args.output:
            prepare_output(args.output)
            write_json(args.output / "inspection.json", report)
            print(json.dumps({"inspection": str(args.output / "inspection.json"), "system_changes": False}))
        else:
            print(json.dumps(report, indent=2))
        return 0
    host = numeric_host()
    if os.sched_getscheduler(0) != os.SCHED_OTHER:
        raise SystemExit("Run the probe from normal SCHED_OTHER scheduling, not a realtime shell")
    for executable in (ETHTOOL, PING, IP, TASKSET):
        if not os.access(executable, os.X_OK):
            raise SystemExit(f"Missing executable: {executable}; nothing was installed")
    directory = args.output or ROOT / "runs/fr3_bottle" / (
        "network-latency-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-") + uuid.uuid4().hex[:6])
    with experiment_lock():
        check_route(host, args.interface)
        assert_link(snapshot(args.interface))
        prepare_output(directory)
        print(json.dumps({"output": str(directory), "stop_file": str(directory / "STOP")}), flush=True)
        report = run_experiment(args, host, directory)
    print(json.dumps({"summary": str(directory / "summary.json"),
                      "comparison_completed": report["comparison_completed"],
                      "restoration_verified": report["restoration"]["verified"]}))
    return 0 if report["comparison_completed"] else 1


if __name__ == "__main__":
    sys.exit(main())
