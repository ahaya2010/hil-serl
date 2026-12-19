#!/usr/bin/env python3
"""Read-only host/FCI audit. Never configure or start any control handler."""

import argparse
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def version_tuple(text):
    match = re.fullmatch(r'(\d+)\.(\d+)\.(\d+)(?:[-+][\w.]+)?', text)
    if match is None:
        raise ValueError('Version must be major.minor.patch')
    return tuple(map(int, match.groups()))


def assess(system_image, library_version, api_present, connected):
    blockers = []
    if not system_image:
        blockers.append('System Image not verified in Desk')
    elif version_tuple(system_image) < (5, 9, 0):
        blockers.append('System Image is below native async minimum 5.9.0')
    if not library_version or version_tuple(library_version) < (0, 18, 0) or not api_present:
        blockers.append('Native async API missing from loaded library')
    if not connected:
        blockers.append('Read-only FCI connection not established')
    return dict(version_candidate=not blockers, blockers=blockers,
                native_async_motion_verified=False, motion_started=False)


def robot_worker():
    """Separate process provides a bounded connection timeout without motion."""
    import pylibfranka as franka
    result = dict(library_version=franka.__version__,
                  async_api_present=hasattr(franka, 'AsyncPositionControlHandler'),
                  connected=False, motion_started=False)
    host = os.environ.get('FR3_ROBOT_HOST')
    if not host:
        result['error'] = 'Set FR3_ROBOT_HOST for read-only FCI connection'
    else:
        try:
            robot = franka.Robot(host, franka.RealtimeConfig.kIgnore)
            state = robot.read_once()
            result.update(connected=True, host_received_monotonic_ns=time.monotonic_ns(),
                          robot_mode=str(state.robot_mode), errors=str(state.current_errors),
                          q=list(state.q))
        except Exception as error:
            result['error'] = str(error).replace(host, '<robot-host>')
    print(json.dumps(result))


def audit(args):
    environment = os.environ.copy()
    if args.library_dir:
        environment['PYTHONPATH'] = str(args.library_dir.resolve()) + os.pathsep + environment.get('PYTHONPATH', '')
    report = dict(checked_utc=datetime.now(timezone.utc).isoformat(),
                  kernel=platform.release(), python=sys.version.split()[0],
                  system_image=args.system_image,
                  system_image_source='operator Desk report' if args.system_image else 'unknown',
                  motion_started=False)
    devices = []
    for device in Path('/sys/bus/usb/devices').glob('*'):
        if not (device / 'idVendor').is_file():
            continue
        devices.append({key: (device / key).read_text().strip() if (device / key).is_file() else None
                        for key in ('idVendor', 'idProduct', 'product')})
    report['usb_devices'] = devices
    report['video_devices'] = [{ 'path': '/dev/' + p.parent.name, 'name': p.read_text().strip()}
                               for p in Path('/sys/class/video4linux').glob('*/name')]
    command = [sys.executable, str(Path(__file__).resolve()), '--robot-worker']
    try:
        process = subprocess.run(command, env=environment, capture_output=True, text=True, timeout=12)
        if process.returncode:
            report['robot'] = dict(connected=False, error=process.stderr[-2000:])
        else:
            report['robot'] = json.loads(process.stdout)
    except (subprocess.TimeoutExpired, json.JSONDecodeError) as error:
        report['robot'] = dict(connected=False, error=type(error).__name__)
    for name, command in {
        'system_libfranka': ['dpkg-query', '-W', 'libfranka*'],
        'old_reader_linkage': ['ldd', str(ROOT / 'runs/fr3_bottle/native/fr3_read_state')],
        'zed_linkage': ['ldd', str(ROOT / 'runs/fr3_bottle/native/zed_capture')],
    }.items():
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=5)
            report[name] = (result.stdout + result.stderr).strip()
        except (OSError, subprocess.TimeoutExpired) as error:
            report[name] = str(error)
    robot = report['robot']
    report['assessment'] = assess(args.system_image, robot.get('library_version'),
                                  robot.get('async_api_present', False), robot['connected'])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(dict(report=str(args.output), **report['assessment'], robot=robot), indent=2))
    return 0 if report['assessment']['version_candidate'] else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library-dir', type=Path, help='Python package directory containing pylibfranka (for example runs/fr3_usb_insert/vendor)')
    parser.add_argument('--system-image', help='Full version read by operator in Desk; never inferred from serverVersion')
    parser.add_argument('--output', type=Path, default=ROOT / 'runs/fr3_usb_insert' / f'preflight-{time.time_ns()}.json')
    parser.add_argument('--robot-worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.robot_worker:
        robot_worker()
        return 0
    if args.system_image:
        version_tuple(args.system_image)
    return audit(args)


if __name__ == '__main__':
    raise SystemExit(main())
