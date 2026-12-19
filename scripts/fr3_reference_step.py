#!/usr/bin/env python3
"""Execute one separately reviewed waypoint; never chains, retries or clears errors."""

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'serl_robot_infra'))
from tabletop_pick.reference import completion_check, pose_matrix, segment_fields, write_segment


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--index', type=int, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--execute', action='store_true', help='Read live state and execute one reviewed segment')
    source.add_argument('--state-json', type=Path, help='Offline only: use a saved robot snapshot; never connect')
    parser.add_argument('--controller', choices=('joint', 'cartesian'), default='joint')
    args = parser.parse_args(argv)
    plan = json.loads(args.plan.read_text())
    if not 0 <= args.index < len(plan['waypoints']):
        raise ValueError('Invalid waypoint index')
    if args.execute and not os.environ.get('FR3_ROBOT_HOST'):
        raise ValueError('Need deployment host for execution')
    completed = args.plan.parent / f'completed-{args.index:02d}.json'
    attempted = args.plan.parent / f'attempted-{args.index:02d}.json'
    if args.execute and (completed.exists() or attempted.exists() or
                         any(args.plan.parent.glob(f'step-{args.index:02d}-*/execution.json'))):
        raise ValueError('Segment was already attempted; re-observe and create a new reviewed plan')
    expected = plan['start']
    if args.index:
        previous = args.plan.parent / f'completed-{args.index - 1:02d}.json'
        if not previous.is_file():
            raise ValueError('Previous segment has no successful completion; refusing to continue')
        result = json.loads(previous.read_text())
        if not result['ok']:
            raise ValueError('Previous segment did not complete')
        expected = result['after']['arm']['O_T_EE']
    prefix = 'step' if args.execute else 'offline-check'
    folder = args.plan.parent / f'{prefix}-{args.index:02d}-{uuid.uuid4().hex[:6]}'
    folder.mkdir()
    native = ROOT / 'runs/fr3_bottle/native'
    controller_args = ['--joint-impedance'] if args.controller == 'joint' else []

    def read():
        result = subprocess.run([str(native / 'fr3_read_state'), '--all'], capture_output=True,
                                text=True, timeout=10)
        state = json.loads(result.stdout)
        if result.returncode or not state['arm']['ok'] or not state['gripper']['ok']:
            save(folder / 'read_failure.json', state)
            raise RuntimeError('Fresh robot/gripper read failed')
        return state

    before = read() if args.execute else json.loads(args.state_json.read_text())
    save(folder / 'before.json', before)
    if not before['arm']['ok'] or not before['gripper']['ok']:
        raise ValueError('Robot/gripper snapshot must be complete')
    if before['gripper']['is_grasped']:
        raise ValueError('This procedure only supports an empty gripper')
    current, expected = pose_matrix(before['arm']['O_T_EE']), pose_matrix(expected)
    rotation_error = (Rotation.from_matrix(current[:3, :3]).inv() *
                      Rotation.from_matrix(expected[:3, :3])).magnitude()
    if np.linalg.norm(current[:3, 3] - expected[:3, 3]) > .002 or rotation_error > .01:
        raise ValueError('Robot moved since the reviewed start; re-observe and replan')
    reference = json.loads((ROOT / plan['reference_capture'] / 'robot_after.json').read_text())['arm']
    if not np.allclose(before['arm']['F_T_EE'], reference['F_T_EE'], atol=1e-6, rtol=0):
        raise ValueError('Configured end-effector frame changed since teaching')
    target = plan['waypoints'][args.index]['target']
    fields = segment_fields(before['arm'], target, plan['minimum_ee_z_m'])
    if not args.execute:
        fields['reviewed'] = 0  # Native --execute rejects offline artifacts.
    request = folder / 'segment.txt'
    write_segment(request, fields)
    save(folder / 'request.json', fields)
    checked = subprocess.run([str(native / 'fr3_move_segment'), '--check', str(request)] + controller_args,
                             capture_output=True, text=True, timeout=10)
    save(folder / 'check.json', json.loads(checked.stdout))
    if checked.returncode:
        raise RuntimeError('Native trajectory check rejected segment')
    if not args.execute:
        print(json.dumps({'directory': str(folder), 'checked': True, 'motion_sent': False,
                          'robot_connection_attempted': False, 'source_snapshot': str(args.state_json)}))
        return 0
    # Atomic, persistent attempt claim. A timeout, crash or failed move requires
    # a newly reviewed plan instead of allowing this command to be retried.
    with attempted.open('x') as attempt:
        json.dump({'directory': str(folder), 'index': args.index,
                   'controller': args.controller, 'claimed_unix_s': time.time()}, attempt)
    print(json.dumps({'directory': str(folder), 'index': args.index, 'duration_s': fields['duration']}), flush=True)
    with (folder / 'execution.json').open('w') as out, (folder / 'execution.stderr').open('w') as err:
        process = subprocess.Popen([str(native / 'fr3_move_segment'), '--execute', str(request)] + controller_args,
                                   stdout=out, stderr=err)
        try:
            process.wait(timeout=fields['duration'] + 15)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            process.send_signal(signal.SIGINT)
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            raise
    execution = json.loads((folder / 'execution.json').read_text())
    after = read()
    save(folder / 'after.json', after)
    acceptance = completion_check(before, after, target)
    report = {'ok': process.returncode == 0 and execution['ok'] and
              acceptance['ok'], 'acceptance': acceptance,
              'index': args.index, 'directory': str(folder), 'execution': execution, 'after': after,
              'measured_target_error_mm': float(np.linalg.norm(
                  np.asarray(after['arm']['O_T_EE'])[12:15] - np.asarray(target)[12:15]) * 1000),
              'measured_delta_mm': ((np.asarray(after['arm']['O_T_EE'])[12:15] -
                                     np.asarray(before['arm']['O_T_EE'])[12:15]) * 1000).tolist(),
              'finished_unix_s': time.time()}
    save(folder / 'report.json', report)
    if report['ok']:
        save(completed, report)
    print(json.dumps({key: report[key] for key in ('ok', 'index', 'directory',
                      'measured_target_error_mm', 'measured_delta_mm')}, indent=2))
    return 0 if report['ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
