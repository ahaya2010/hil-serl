#!/usr/bin/env python3
"""Set one wrist's output voltage using setxPanelVout; no robot motion or gripper commands."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'serl_robot_infra'))
from usb_insertion.session_lock import hardware_session


def set_output(sdk, robot, opt):
    ec = {}
    state = robot.operationState(ec)
    if ec.get('ec') != 0:
        raise RuntimeError(f'operationState: {ec}')
    if state != sdk.OperationState.idle:
        raise RuntimeError(f'Robot must already be idle; current state: {state}. '
                           'Exit teleoperation/drag/recording normally first.')
    ec = {}
    robot.setxPanelVout(opt, ec)
    if ec.get('ec') != 0:
        raise RuntimeError(f'setxPanelVout({opt}): {ec}')
    return dict(status='command_accepted', sdk_result=ec,
                voltage_measured=False, rs485_configuration_changed=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', required=True, choices=('left', 'right'))
    parser.add_argument('--voltage', required=True, choices=('24', '12', 'off', 'keep'))
    parser.add_argument('--robot-ip')
    parser.add_argument('--local-ip', default=os.environ.get('LUOSHI_LOCAL_HOST'))
    parser.add_argument('--sdk-root', type=Path,
                        default=ROOT / 'xcore/xcoresdk_python-v0.7.1.ar_6')
    parser.add_argument('--execute', action='store_true', help='Apply the setting; otherwise print only')
    args = parser.parse_args()
    host = args.robot_ip or os.environ.get(f'LUOSHI_ARM_{args.arm.upper()}_HOST')
    if not host or not args.local_ip:
        parser.error('Source configs/local/luoshi-session.env or pass --robot-ip and --local-ip')
    opt = {'off': 0, 'keep': 1, '12': 2, '24': 3}[args.voltage]
    result = dict(arm=args.arm, robot_ip=host, method='setxPanelVout', opt=opt,
                  requested_voltage=args.voltage, status='preview_only')
    if not args.execute:
        print(json.dumps(result, indent=2))
        print('No connection made. Add --execute to apply to this arm only.')
        return 0
    sdk_root = args.sdk_root.resolve()
    if not sdk_root.is_dir():
        parser.error('SDK directory does not exist')
    sys.path.insert(0, str(sdk_root))
    from Release.linux import xCoreSDK_python as sdk
    token = hashlib.sha256(host.encode()).hexdigest()[:24]
    directory = ROOT / 'runs/luoshi_hil/diagnostics' / f'wrist-power-{args.arm}-{time.time_ns()}'
    directory.mkdir(parents=True, exist_ok=False)
    os.chdir(directory)  # Keep SDK diagnostic logs alongside the report.
    try:
        with hardware_session(Path('/tmp') / f'luoshi-capture-{token}.lock'):
            robot = sdk.ArRobot()
            connected = False
            try:
                robot.connectToRobot(host, args.local_ip)
                connected = True
                result.update(set_output(sdk, robot, opt))
            finally:
                if connected:
                    ec = {}
                    robot.disconnectFromRobot(ec)
                    result['disconnect_result'] = ec
                    if ec.get('ec') != 0:
                        raise RuntimeError(f'disconnectFromRobot: {ec}')
    except Exception as exc:
        result.update(status='failed', error=f'{type(exc).__name__}: {exc}')
    report = directory / 'report.json'
    report.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print(f'Report: {report}')
    print('SDK acceptance is not voltage measurement. Check the wrist output/indicator on site. '
          'No RS485 mode, baud rate, gripper initialization or motion command was sent.')
    return 0 if result['status'] == 'command_accepted' else 1


if __name__ == '__main__':
    raise SystemExit(main())
