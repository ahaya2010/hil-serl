#!/usr/bin/env python3
"""Read a stationary taught reset pose. Never enable or move the robot."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'serl_robot_infra'))

from luoshi_env.motion import ProbeRobot, matrix, rotation_error
from luoshi_env.session_config import deployment, load
from usb_insertion.session_lock import hardware_session


def capture(sdk, spec, arm):
    probe = ProbeRobot(sdk, spec['host'], spec['local'],
                       teleop_settings=spec['settings'], arm_id=arm)
    try:
        snapshot = probe.inspect()
        if probe.call(probe.robot.operationState) != sdk.OperationState.idle:
            raise RuntimeError('Exit teleoperation first; taught pose requires idle')
        first = matrix(snapshot['initial_tcp'])
        for _ in range(3):
            time.sleep(.1)
            if probe.call(probe.robot.operationState) != sdk.OperationState.idle:
                raise RuntimeError('Robot left idle while reading taught pose')
            dq = np.asarray(probe.call(probe.robot.jointVel))
            if dq.shape != (7,) or not np.isfinite(dq).all() or np.max(np.abs(dq)) > .01:
                raise RuntimeError(f'Robot is not stationary: joint velocities {dq.tolist()}')
            pose = probe.call(probe.robot.cartPosture, sdk.CoordinateType.flangeInBase)
            tcp = matrix(sdk.utility.postureToTransArray(list(pose.trans) + list(pose.rpy))) @ probe.tcp
            if np.linalg.norm(tcp[:3, 3] - first[:3, 3]) > .0001 or rotation_error(tcp[:3, :3], first[:3, :3]) > np.radians(.05):
                raise RuntimeError('Taught pose changed during capture; hold still and retry')
        snapshot['initial_tcp'] = tcp.tolist()
        snapshot['joint_positions'] = probe.call(probe.robot.jointPos)
        target = dict(schema='luoshi-reset-pose-v1', arm=arm,
                      tcp_in_base=tcp.tolist(), joint_positions=snapshot['joint_positions'],
                      flange_T_tcp=snapshot['flange_T_tcp'], base_pose=snapshot['base_pose'],
                      robot_id_sha256=snapshot['robot_info']['id_sha256'],
                      captured_unix_ns=time.time_ns(), read_only=True)
        return dict(target=target, snapshot=snapshot)
    finally:
        if probe.connected:
            probe.call(probe.robot.disconnectFromRobot)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--arm', required=True)
    parser.add_argument('--output', type=Path, required=True, help='New directory; existing captures are never overwritten')
    parser.add_argument('--sdk-root', type=Path, default=ROOT/'xcore/xcoresdk_python-v0.7.1.ar_6')
    args = parser.parse_args()
    arms, _ = deployment(load(args.config), 'live')
    if args.arm not in arms:
        parser.error('Arm is not in the selected configuration')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(args.sdk_root.resolve()))
    from Release.linux import xCoreSDK_python as sdk
    spec = arms[args.arm]
    token = hashlib.sha256(spec['host'].encode()).hexdigest()[:24]
    os.chdir(output)
    with hardware_session(Path('/tmp')/f'luoshi-capture-{token}.lock'):
        result = capture(sdk, spec, args.arm)
    for name, value in result.items():
        (output/f'{name}.json').write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n')
    print(json.dumps(dict(target=str(output/'target.json'),
                         tcp_in_base=result['target']['tcp_in_base'], motion_sent=False), indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
