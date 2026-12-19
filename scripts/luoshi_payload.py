#!/usr/bin/env python3
"""Inspect or explicitly restore one arm's previously confirmed deployment load."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'serl_robot_infra'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--arm', required=True)
    parser.add_argument('--execute', action='store_true',
                        help='Restore confirmed load; default is read-only inspection')
    parser.add_argument('--sdk-root', type=Path,
                        default=ROOT / 'xcore/xcoresdk_python-v0.7.1.ar_6')
    args = parser.parse_args()
    from luoshi_env.session_config import load
    from luoshi_env.payload import read_reference, read_runtime_reference
    from luoshi_env.payload_service import inspect_payload, restore_payload
    from usb_insertion.session_lock import hardware_session
    config = load(args.config)
    if args.arm not in config['arms']:
        parser.error('Arm is not enabled in this configuration')
    arm = config['arms'][args.arm]
    host, local = os.environ.get(arm['host_env']), os.environ.get(arm['local_env'])
    if not host or not local or host == local:
        parser.error('Source the session environment with distinct robot/local addresses')
    if not arm.get('runtime_payload_reference') or not arm.get('payload_reference'):
        parser.error('Require an explicitly confirmed runtime payload profile')
    reference = arm['payload_reference']
    training = read_reference(ROOT / reference['path'], reference['prefix'], host=host)
    runtime = read_runtime_reference(ROOT / arm['runtime_payload_reference'], args.arm, training)
    sys.path.insert(0, str(args.sdk_root.resolve()))
    from Release.linux import xCoreSDK_python as sdk
    directory = ROOT / 'runs/luoshi_hil/diagnostics' / f'payload-{args.arm}-{time.time_ns()}'
    directory.mkdir(parents=True, exist_ok=False)
    report = dict(arm=args.arm, read_only=not args.execute, profile=runtime,
                  motion_requested=False, status='started')
    token = hashlib.sha256(host.encode()).hexdigest()[:24]
    os.chdir(directory)
    try:
        with hardware_session(Path('/tmp') / f'luoshi-capture-{token}.lock'):
            robot = sdk.ArRobot()
            connected = False
            try:
                robot.connectToRobot(host, local)
                connected = True
                report['inspection'] = inspect_payload(sdk, robot)
                if args.execute:
                    restore_payload(sdk, robot, runtime['load'], report)
                else:
                    report['status'] = 'inspected'
            finally:
                if connected:
                    ec = {}
                    robot.disconnectFromRobot(ec)
                    report['disconnect_result'] = ec
                    if ec.get('ec') != 0:
                        raise RuntimeError(f'disconnectFromRobot: {ec}')
    except Exception as exc:
        report.update(status='failed', error=f'{type(exc).__name__}: {exc}')
    path = directory / 'report.json'
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print('Report:', path)
    return int(report['status'] == 'failed')


if __name__ == '__main__':
    raise SystemExit(main())
