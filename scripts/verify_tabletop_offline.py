#!/usr/bin/env python3
"""Audit saved tabletop paths and recordings. Only native --check is permitted."""

import argparse
import copy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'serl_robot_infra'))
from tabletop_pick.cameras import load_frame, load_metadata, pair_receipts, policy_images
from tabletop_pick.recording import associate_states
from tabletop_pick.reference import pose_matrix, segment_fields, write_segment


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def audit_path(plan_path, state_path, output):
    plan = json.loads(plan_path.read_text())
    state = json.loads(state_path.read_text())['arm']
    if not np.allclose(state['O_T_EE'], plan['start'], atol=1e-6, rtol=0):
        raise ValueError('Saved snapshot does not match the path start')
    environment = os.environ.copy()
    environment.pop('FR3_ROBOT_HOST', None)
    binary = ROOT / 'runs/fr3_bottle/native/fr3_move_segment'

    def check(request):
        # There is deliberately no branch that can launch --execute or a reader.
        process = subprocess.run([str(binary), '--check', str(request), '--joint-impedance'],
                                 env=environment, text=True, capture_output=True, timeout=10)
        result = json.loads(process.stdout)
        if result['motion_may_have_started'] or result['callbacks']:
            raise RuntimeError('Offline native checker unexpectedly reported motion')
        return process.returncode, result

    checks = []
    first_fields = None
    for index, point in enumerate(plan['waypoints']):
        fields = segment_fields(state, point['target'], plan['minimum_ee_z_m'])
        fields['reviewed'] = 0
        request = output / f'nominal-{index:02d}.txt'
        write_segment(request, fields)
        code, result = check(request)
        if code or not result['ok']:
            raise ValueError(f'Nominal segment {index} failed: {result}')
        checks.append({'index': index, 'kind': point['kind'], 'duration_s': fields['duration'], 'ok': True})
        first_fields = fields if first_fields is None else first_fields
        state = copy.deepcopy(state)
        state['O_T_EE'] = point['target']
    # Above poses are hypothetical; q/payload come from the saved snapshot.
    # This checks path/request math, not IK, clearance or real-world tracking.
    mutants = {}
    for name, field, value in [('zero_speed', 'speed', 0), ('excess_force', 'force', 21),
                               ('excess_torque', 'torque', 6), ('short_duration', 'duration', 1),
                               ('nonfinite_mass', 'mass_ee', float('nan')),
                               ('invalid_acceptance', 'reviewed', 2)]:
        bad = copy.deepcopy(first_fields)
        bad[field] = value
        mutants[name] = bad
    bad = copy.deepcopy(first_fields)
    bad['target'][12] = bad['high'][0] + .01
    mutants['outside_workspace'] = bad
    bad = copy.deepcopy(first_fields)
    bad['target'][0] = 2.
    mutants['nonrigid_pose'] = bad
    bad = copy.deepcopy(first_fields)
    bad['joint_high'][0] = bad['joint_low'][0]
    mutants['empty_joint_interval'] = bad
    rejections = []
    for name, fields in mutants.items():
        request = output / f'invalid-{name}.txt'
        write_segment(request, fields)
        code, result = check(request)
        if not code or result['ok']:
            raise ValueError(f'Invalid request was accepted: {name}')
        rejections.append({'case': name, 'rejected': True, 'reason': result['error']})
    return {'plan': str(plan_path), 'source_state': str(state_path), 'nominal_segments': checks,
            'invalid_requests': rejections, 'controller': 'joint_impedance',
            'nominal_states_synthetic_after_first': True,
            'joint_feasibility_validated': False, 'collision_clearance_validated': False,
            'live_tracking_validated': False, 'requests_marked_reviewed': False}


def audit_capture(directory, output):
    metadata = {source: load_metadata(directory / source, source) for source in ('d405', 'zed')}
    cameras = {}
    for source, meta in metadata.items():
        depth_valid, contrasts = [], []
        for index, sample in enumerate(meta['samples']):
            frame = load_frame(directory / source, source, index, meta)
            contrasts.append(float(frame.rgb.std()))
            if frame.depth_m is not None:
                depth_valid.append(float(np.isfinite(frame.depth_m).mean()))
            if source == 'zed':
                folder = directory / source / sample['frame_directory']
                right_path = folder / ('right.ppm' if (folder / 'right.ppm').exists() else 'right.png')
                right = cv2.imread(str(right_path))
                if right is None or right.shape != frame.rgb.shape or right.dtype != np.uint8:
                    raise ValueError(f'Missing or incompatible ZED right image: {right_path}')
        if min(contrasts) <= 1:
            raise ValueError('Low-contrast frame in recording')
        cameras[source] = {'decoded_frames': meta['frames'], 'minimum_rgb_std': min(contrasts),
                           'mean_valid_depth_fraction': float(np.mean(depth_valid)) if depth_valid else None}
    pairs = pair_receipts(metadata['d405']['samples'], metadata['zed']['samples'], 75.)
    result = {'capture': str(directory), 'cameras': cameras, 'pairs': len(pairs),
              'pair_fraction': len(pairs) / max(m['frames'] for m in metadata.values()),
              'maximum_receipt_skew_ms': max(p['receipt_skew_ms'] for p in pairs),
              'exposure_synchronization_validated': False, 'training_actions_available': False}
    if result['pair_fraction'] < .8:
        raise ValueError('Insufficient image pairs')
    if (directory / 'arm_states.jsonl').exists():
        rows = [json.loads(line) for line in (directory / 'arm_states.jsonl').read_text().splitlines()]
        links, stats = associate_states(rows, pairs, metadata['d405']['samples'], metadata['zed']['samples'])
        save(output / f'{directory.name}-associations.json', {'pairs': links, 'statistics': stats})
        result['robot'] = stats
    pair = pairs[len(pairs) // 2]
    images = policy_images(*(load_frame(directory / source, source, pair[f'{source}_index'], metadata[source])
                             for source in ('d405', 'zed')))
    np.savez_compressed(output / f'{directory.name}-policy-images.npz', **images)
    result['policy_image_shapes'] = {key: list(value.shape) for key, value in images.items()}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--state-json', type=Path, required=True)
    parser.add_argument('--capture', type=Path, action='append', default=[])
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    output = ROOT / 'runs/fr3_tabletop_pick' / f'offline-audit-{stamp}-{uuid.uuid4().hex[:6]}'
    output.mkdir()
    report = {'ok': False, 'hardware_opened': False, 'motion_sent': False, 'gripper_commands_sent': False}
    try:
        report['path'] = audit_path(args.plan, args.state_json, output)
        report['captures'] = [audit_capture(path, output) for path in args.capture]
        report['ok'] = True
    except Exception as error:
        report['error'] = f'{type(error).__name__}: {error}'
    finally:
        save(output / 'report.json', report)
    print(json.dumps({'report': str(output / 'report.json'), 'ok': report['ok'],
                      'error': report.get('error'), 'hardware_opened': False}, indent=2))
    return 0 if report['ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
