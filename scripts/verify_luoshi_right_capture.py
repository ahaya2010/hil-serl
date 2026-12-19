#!/usr/bin/env python3
"""Reopen a static right-arm capture, audit causal references and render a preview.

This offline command never imports robot/camera SDKs or opens devices.
"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'serl_robot_infra'))
from usb_insertion.recording import atomic_json


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def stats(values):
    return {key: float(np.percentile(values, percentile)) for key, percentile in
            [('min', 0), ('p50', 50), ('p95', 95), ('p99', 99), ('max', 100)]}


def audit(root):
    session = json.loads((root / 'session.json').read_text())
    run_report = json.loads((root / 'report.json').read_text())
    require(session['mode'] == 'observe', 'This verifier currently audits static observe captures only')
    require(run_report['status'] == 'passed' and not run_report['motion_enabled'], 'Capture did not pass')
    require(not session['training_eligible'] and session['gripper_feedback'] is None, 'Invalid diagnostic contract')
    observations = rows(root / 'observations.jsonl')
    robot = rows(root / 'robot/states.jsonl')
    require(len(observations) == run_report['observations'] and len(observations) >= 2, 'Observation count mismatch')
    robot_by_id = {r['sequence']: r for r in robot}
    require(len(robot_by_id) == len(robot), 'Duplicate robot sequence')
    require(np.all(np.diff([r['host_received_monotonic_ns'] for r in robot]) > 0), 'Robot clock regression')
    for row in robot:
        require(not row['sent_to_robot'] and row['action_source'] == 'none', 'Unexpected robot command')
        for key, length in [('q', 7), ('dq', 7), ('tcp', 16)]:
            require(len(row[key]) == length and np.isfinite(row[key]).all(), 'Invalid robot ' + key)
    require(all(e['kind'] == 'done' and e['error'] is None for e in rows(root/'events.jsonl')), 'Unexpected event')
    camera_reports, manifests, hashes = {}, {}, {}
    for source in ('right_wrist', 'scene'):
        frames = rows(root / source / 'frames.jsonl')
        require(len(frames) == len(list((root/source).glob('frame-*.npz'))), 'Manifest/raw frame count mismatch')
        require(len(frames) == run_report['received_counts']['camera:' + source], 'IPC frame count mismatch')
        for key in ('sequence', 'host_received_monotonic_ns', 'device_time'):
            require(np.all(np.diff([r[key] for r in frames]) > 0), 'Camera sequence/clock regression')
        valid_depth, gaps = [], 0
        manifests[source] = {r['sequence']: r for r in frames}
        for index, frame in enumerate(frames):
            require(frame['saved_index'] == index, 'Saved frame index mismatch')
            path = (root / frame['file']).resolve()
            require(root.resolve() in path.parents, 'Frame outside capture directory')
            hashes[frame['file']] = hashlib.sha256(path.read_bytes()).hexdigest()
            with np.load(path, allow_pickle=False) as data:
                meta = json.loads(str(data['metadata_json']))
                require(all(frame[k] == v for k, v in meta.items()), 'Embedded metadata differs from manifest')
                rgb = data['rgb']
                calibration = meta['camera_extra']['calibration']
                intrinsics = calibration['color_intrinsics']
                require(rgb.shape == (intrinsics['height'], intrinsics['width'], 3)
                        and rgb.dtype == np.uint8, 'RGB shape/type/intrinsics mismatch')
                require(calibration['serial'] == session['cameras'][source], 'Camera serial mismatch')
                if source == 'right_wrist':
                    depth = data['depth_raw']
                    require(depth.shape == rgb.shape[:2] and depth.dtype == np.uint16, 'Depth shape/type mismatch')
                    require(meta['camera_extra']['depth_scale_m'] > 0, 'Invalid depth scale')
                    valid_depth.append(float(np.mean(depth > 0)))
                    gaps += frame['missing_device_frame_ids']
        units = 1e6 if source == 'scene' else 1.
        intervals = np.diff([f['device_time'] for f in frames]) / units
        camera_reports[source] = dict(frames=len(frames), device_interval_ms=stats(intervals),
            device_intervals_over_50ms=int(np.sum(intervals > 50)),
            missing_device_frame_ids=None if source == 'scene' else gaps,
            sequence_kind='software_counter' if source == 'scene' else 'device_frame_id',
            valid_depth_fraction=stats(valid_depth) if valid_depth else None)
    cutoffs = [o['cutoff_monotonic_ns'] for o in observations]
    require(np.all(np.diff(cutoffs) > 0), 'Observation clock regression')
    for index, observation in enumerate(observations):
        cutoff = observation['cutoff_monotonic_ns']
        require(observation['index'] == index and observation['action_source'] == 'none', 'Invalid observation')
        for source in ('robot', 'right_wrist', 'scene'):
            row = observation['robot'] if source == 'robot' else observation['cameras'][source]
            original = robot_by_id[row['sequence']] if source == 'robot' else manifests[source][row['sequence']]
            require(all(row[k] == v for k, v in original.items()), 'Observation/source record mismatch')
            require(row['host_received_monotonic_ns'] <= row['host_available_monotonic_ns']
                    <= row['parent_received_monotonic_ns'] <= cutoff, 'Noncausal observation reference')
            age = (cutoff - row['host_received_monotonic_ns']) / 1e6
            require(abs(age - row['age_ms']) < 1e-6 and age <= (50 if source == 'robot' else 100), 'Age mismatch')
        skew = abs(observation['cameras']['right_wrist']['host_received_monotonic_ns'] -
                   observation['cameras']['scene']['host_received_monotonic_ns']) / 1e6
        require(abs(skew - observation['camera_receipt_skew_ms']) < 1e-6 and skew <= 50, 'Camera skew mismatch')
    for name in ('report.json', 'session.json', 'events.jsonl', 'observations.jsonl',
                 'robot/states.jsonl', 'robot/initial-state.json', 'robot/report.json',
                 'right_wrist/frames.jsonl', 'scene/frames.jsonl'):
        hashes[name] = hashlib.sha256((root/name).read_bytes()).hexdigest()
    matrices = np.array([r['tcp'] for r in robot]).reshape(-1, 4, 4)
    displacement = np.linalg.norm(matrices[:, :3, 3] - matrices[0, :3, 3], axis=1)
    report = dict(status='passed', raw_capture=str(root.resolve()), observations=len(observations),
        observation_interval_ms=stats(np.diff(cutoffs)/1e6), cameras=camera_reports,
        robot_states=len(robot), max_tcp_displacement_from_first_mm=float(max(displacement)*1000),
        max_abs_joint_speed_rad_s=float(np.max(np.abs([r['dq'] for r in robot]))),
        camera_age_ms=run_report['age_ms'], camera_receipt_skew_ms=run_report['camera_receipt_skew_ms'],
        causal_references_verified=True, every_raw_frame_reopened=True,
        camera_mount_verified=session.get('camera_mount_verified', False),
        d405_physical_mount=session.get('d405_physical_mount', 'not_recorded_in_historical_session'),
        camera_role_note=session.get('camera_role_note', 'Historical logical channel; mounting was not yet recorded'),
        commands_sent=0, exposure_synchronized=False, training_eligible=False)
    return report, hashes, observations


def render(root, output, observations):
    executable = shutil.which('ffmpeg')
    require(executable, 'ffmpeg is required for the H.264 preview')
    command = [executable, '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', '1504x660',
               '-r', '20', '-i', '-', '-an', '-c:v', 'libx264', '-preset', 'fast', '-crf', '23',
               '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(output/'preview.mp4')]
    first_cutoff = observations[0]['cutoff_monotonic_ns']
    with (output/'ffmpeg.log').open('w') as log:
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=log)
        try:
            for index, observation in enumerate(observations):
                canvas = np.full((660, 1504, 3), 24, np.uint8)
                def label(text, x, y, scale=.65):
                    cv2.putText(canvas, text, (x,y), cv2.FONT_HERSHEY_SIMPLEX, scale, (235,235,235), 1, cv2.LINE_AA)
                elapsed = (observation['cutoff_monotonic_ns'] - first_cutoff)/1e9
                label(f'REAL HARDWARE | STATIC OBSERVATION | t={elapsed:.2f}s | obs={index}', 18, 30, .8)
                label('D405 / wrist image channel / RGB + depth', 12, 62)
                label('ZED Mini / fixed scene / rectified LEFT RGB', 660, 62)
                for source, x, width in [('right_wrist',0,640), ('scene',650,854)]:
                    row = observation['cameras'][source]
                    with np.load(root/row['file'], allow_pickle=False) as data:
                        bgr = cv2.cvtColor(data['rgb'], cv2.COLOR_RGB2BGR)
                    canvas[80:560, x:x+width] = cv2.resize(bgr, (width,480))
                    label(f'receipt age {row["age_ms"]:.1f} ms', x+12, 589)
                tcp = np.array(observation['robot']['tcp']).reshape(4,4)[:3,3]*1000
                label('Right TCP in base [mm]: ' + ', '.join(f'{v:.3f}' for v in tcp), 12, 620)
                label(f'robot age {observation["robot"]["age_ms"]:.1f} ms | no commands | receipt alignment only', 700, 620)
                label('No gripper values, rewards or human actions fabricated. This is not a training episode.', 12, 649, .55)
                if index == len(observations)//2:
                    require(cv2.imwrite(str(output/'preview.png'), canvas), 'Could not save preview')
                process.stdin.write(canvas.tobytes())
        finally:
            process.stdin.close()
            code = process.wait(timeout=60)
        require(code == 0, 'ffmpeg failed; see ffmpeg.log')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    require(not (ROOT/'xcore' == args.output.resolve() or ROOT/'xcore' in args.output.resolve().parents),
            'Output must be outside xcore')
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        report, hashes, observations = audit(args.capture)
        atomic_json(args.output/'sha256.json', hashes)
        render(args.capture, args.output, observations)
        report['preview_video'] = 'preview.mp4'
        report['verifier_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    except Exception as exc:
        atomic_json(args.output/'verification.json', dict(status='failed', error=f'{type(exc).__name__}: {exc}'))
        raise
    atomic_json(args.output/'verification.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
