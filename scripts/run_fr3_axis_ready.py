#!/usr/bin/env python3
"""Verify a prepared finite-axis bundle; --execute requires live Idle and clean feedback."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
NATIVE = ROOT / "runs/fr3_usb_insert/native"
EXECUTOR = NATIVE / "fr3_axis_buffered"


def load(path):
    return json.loads(path.read_text())


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def verify(directory):
    manifest = load(directory / "ready.json")
    if manifest["schema"] != "fr3-axis-rt-ready-v1":
        raise ValueError("Unknown prepared bundle")
    for relative, expected in manifest["sha256"].items():
        path = (ROOT / relative).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file():
            raise ValueError("Missing or invalid prepared file")
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Prepared file changed: {relative}")
    return manifest


def network_stats(interface):
    directory = Path("/sys/class/net") / interface
    if not directory.is_dir() or directory.resolve().name != interface:
        raise ValueError("Invalid network interface")
    if (directory / "operstate").read_text().strip() != "up":
        raise RuntimeError("Robot network link is not up")
    return {name: int((directory / "statistics" / name).read_text())
            for name in ("rx_errors", "rx_crc_errors", "rx_dropped")}


def validate_communication(report, before, after):
    if report["error"] or report["elapsed_s"] < 9.9 or report["final_has_errors"]:
        raise RuntimeError("Read-only communication check failed")
    if report["initial_mode"] != 1 or report["final_mode"] != 1 or report["non_idle_samples"]:
        raise RuntimeError("Robot must remain Idle during the communication check")
    if report["loop"]["max_ms"] > 10 or report["read"]["max_ms"] > 10:
        raise RuntimeError("Feedback gap exceeds the 10 ms preflight limit")
    if any(after[key] != before[key] for key in before):
        raise RuntimeError("NIC receive error/drop counters changed; motion blocked")


def command(args, environment, log, timeout=None, stream=False):
    """On interruption, give the native executor time to stop and flush its log."""
    with log.open("w") as output:
        process = subprocess.Popen(args, env=environment, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True)
        try:
            if stream:
                for line in process.stdout:
                    output.write(line)
                    output.flush()
                    print(line.rstrip(), flush=True)
                code = process.wait()
            else:
                text, _ = process.communicate(timeout=timeout)
                output.write(text)
                code = process.returncode
        except (KeyboardInterrupt, subprocess.TimeoutExpired):
            process.send_signal(signal.SIGINT)
            try:
                text, _ = process.communicate(timeout=10)
                output.write(text or "")
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            raise
    if code:
        raise RuntimeError(f"Command failed ({code}); inspect {log}")


def execute(directory, manifest):
    if Path("/sys/kernel/realtime").read_text().strip() != "1":
        raise RuntimeError("PREEMPT_RT is required")
    if resource.getrlimit(resource.RLIMIT_RTPRIO)[0] < 80:
        raise RuntimeError("Real-time scheduling permission is missing")
    boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    if boot != manifest["boot_id"]:
        raise RuntimeError("System rebooted since preparation; repeat system checks")
    host = (ROOT / "configs/local/fr3_usb_host.txt").read_text().strip()
    environment = dict(os.environ, FR3_ROBOT_HOST=host)
    run = directory / ("execution-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                       + "-" + str(time.time_ns()))
    run.mkdir()
    for name in ("limits.json", "origin.json"):
        shutil.copy2(directory / name, run / name)
    print(f"Output: {run}", flush=True)
    audit = {"motion_attempted": False, "ok": False, "prepared_bundle": str(directory)}
    try:
        command([str(NATIVE / "fr3_usb_bridge"), "--inspect"], environment, run / "before.json", 15)
        state = load(run / "before.json")
        if state["robot_mode"] != 1 or state["has_errors"]:
            raise RuntimeError("Robot is not error-free Idle; release the stop and restore Idle locally")
        before = network_stats(manifest["interface"])
        command([str(NATIVE / "fr3_state_latency"), str(run / "communication.json"), "10"],
                environment, run / "communication.log", 20)
        after = network_stats(manifest["interface"])
        save(run / "network.json", {"before": before, "after": after})
        validate_communication(load(run / "communication.json"), before, after)
        # All IK, FK/path checks and speed selection finish before control starts.
        command([str(EXECUTOR), "--plan", str(run)], environment,
                run / "planning.log", 60)
        command([str(EXECUTOR), "--check", str(run)], environment,
                run / "live-check.log", 60)
        plan = load(run / "plan.json")
        stream = load(run / "stream-check.json")
        audit["geometric_check_joint_velocity_rad_s"] = plan["joint_velocity_rad_s"]
        audit["planned_peak_joint_velocity_rad_s"] = stream["max_joint_velocity_rad_s"]
        audit["trajectory"] = stream.get("trajectory", "joint-waypoint-quintic")
        audit["precomputed_samples"] = stream["precomputed_samples"]
        audit["point_count"] = len(plan["points"])
        audit["plan_sha256"] = hashlib.sha256((run / "plan.json").read_bytes()).hexdigest()
        audit["stream_sha256"] = hashlib.sha256((run / "stream-plan.jsonl").read_bytes()).hexdigest()
        audit["control"] = "synchronous_buffered_1khz"
        save(run / "execution-audit.json", audit)
        print(f"Validated {stream['precomputed_samples']} buffered samples; planned peak joint speed "
              f"{stream['max_joint_velocity_rad_s']:.5f} rad/s. Starting finite motion.", flush=True)
        (ROOT / "runs/fr3_usb_insert/active-axis-six-path.txt").write_text(str(run) + "\n")
        audit["motion_attempted"] = True
        command([str(EXECUTOR), "--execute", str(run)], environment,
                run / "execution.log", stream=True)
        report = load(run / "report.json")
        expected = [segment["name"] for segment in plan["segments"]]
        if not report["ok"] or report["final_error_mm"] > .3 or [
                item["name"] for item in report["completed"]] != expected:
            raise RuntimeError("Full path/return completion was not verified")
        audit["ok"] = True
    except BaseException as error:
        audit["error"] = str(error)
        raise
    finally:
        save(run / "execution-audit.json", audit)
        if (run / "states.jsonl").exists() and (run / "states.jsonl").stat().st_size:
            subprocess.run([sys.executable, str(ROOT / "scripts/summarize_fr3_axis.py"), str(run)],
                           env=environment, check=False)
    print(f"Completed all remaining directions and returned to the original start: {run}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", required=True, type=Path)
    parser.add_argument("--execute", action="store_true",
                        help="Move the physical robot after all live checks pass")
    args = parser.parse_args()
    directory = args.prepared.resolve()
    manifest = verify(directory)
    if args.execute:
        execute(directory, manifest)
    else:
        print(json.dumps({"bundle_verified": True, "motion_started": False,
                          "execution_requires": "Explicit --execute, error-free Idle and clean live feedback"}))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError, subprocess.TimeoutExpired) as error:
        print(f"Stopped: {error}", file=sys.stderr)
        raise SystemExit(1)
