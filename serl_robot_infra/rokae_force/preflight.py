"""Local deployment checks. No arm SDK session, camera stream or motion."""

import argparse
import hashlib
from ipaddress import IPv4Address
import json
import os
from pathlib import Path
import subprocess
import sys

from .data import atomic_write


def _run(*args):
    return subprocess.run(args, capture_output=True, text=True, timeout=8, check=False)


def _camera(config):
    import pyrealsense2 as rs

    expected = os.environ["LUOSHI_D405_LEFT_SERIAL"].strip()

    def digest(value):
        return hashlib.sha256(value.encode()).hexdigest()

    devices = rs.context().query_devices()
    cameras = [d for d in devices if "D405" in d.get_info(rs.camera_info.name)]
    matches = [d for d in cameras if digest(d.get_info(rs.camera_info.serial_number)) == digest(expected)]
    return {
        "d405_enumerated": bool(cameras),
        "d405_serial_match": bool(expected) and len(matches) == 1,
        "camera_pin_match": bool(expected) and config.get("camera_serial_sha256", digest(expected)) == digest(expected),
    }


def _network():
    host = IPv4Address(os.environ["LUOSHI_ARM_LEFT_HOST"])
    local = IPv4Address(os.environ["LUOSHI_LOCAL_HOST"])
    checks = {"direct_route": False, "ping_reply": False, "neighbor_resolved": False}
    if (host == local or host.is_multicast or host.is_loopback or host.is_unspecified
            or host.is_reserved or not host.is_private):
        return checks
    route = json.loads(_run("ip", "-j", "route", "get", str(host)).stdout)[0]
    if ("gateway" in route or route.get("prefsrc") != str(local)
            or route.get("type", "unicast") != "unicast"):
        return checks
    checks["direct_route"] = True
    # One ICMP echo to the configured arm only. Never probe other addresses.
    ping = _run("ping", "-n", "-c", "1", "-W", "1", "-I", str(local), str(host))
    checks["ping_reply"] = ping.returncode == 0
    rows = json.loads(_run("ip", "-j", "neigh", "show", "to", str(host), "dev", route["dev"]).stdout)
    checks["neighbor_resolved"] = any(
        row.get("dst") == str(host) and bool(row.get("lladdr"))
        and not {"FAILED", "INCOMPLETE"}.intersection(row.get("state", [])) for row in rows
    )
    return checks


def preflight(config_path):
    checks = {}
    errors = {}
    config = {}
    try:
        config = json.loads(Path(config_path).read_text())
    except (OSError, ValueError):
        checks["calibration"] = False
    commands = {
        "sdk_types": ("rokae_force.hardware", "--check-sdk"),
        "input_libraries": ("rokae_force.operator_io", "--check-libs"),
        "calibration": ("rokae_force.hardware", "--validate", str(config_path)),
    }
    for name, command in commands.items():
        try:
            checks[name] = _run(sys.executable, "-m", *command).returncode == 0
        except (OSError, subprocess.TimeoutExpired) as exc:
            checks[name] = False
            errors[name] = type(exc).__name__
    for name, probe in (("camera", lambda: _camera(config)), ("network", _network)):
        try:
            checks.update(probe())
        except Exception as exc:
            # SDK and OS exception texts may contain device IDs or addresses.
            checks[name] = False
            errors[name] = type(exc).__name__
    return dict(checks=checks, errors=errors, checks_passed=all(checks.values()),
                motion_qualified=False, robot_sdk_connected=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.config.resolve() == args.output.resolve():
        parser.error("Output must be separate from the calibration")
    report = preflight(args.config)
    body = json.dumps(report, indent=2, sort_keys=True) + "\n"
    atomic_write(args.output, lambda f: f.write(body.encode()))
    print(body, end="")
    return 0 if report["checks_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
