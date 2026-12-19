#!/usr/bin/env python3
"""Read-only dual-camera capture and hardware-free tabletop learner checks."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'serl_robot_infra'), str(ROOT / 'examples'),
                str(ROOT / 'serl_launcher')]

import cv2
import numpy as np

from tabletop_pick.cameras import crop_rgb, load_frame, load_metadata, pair_receipts, policy_images


def write_json(path, data):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def new_run(kind):
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    path = ROOT / 'runs/fr3_tabletop_pick' / f'{kind}-{stamp}-{uuid.uuid4().hex[:6]}'
    path.mkdir(parents=True, exist_ok=False)
    return path


def capture(args):
    binaries = {key: args.native_dir / name for key, name in
                (('d405', 'd405_capture'), ('zed', 'zed_capture'))}
    for binary in binaries.values():
        if not binary.is_file():
            raise ValueError(f'Build native camera target first: {binary}')
    if not 0 < args.minimum_pair_fraction <= 1 or not np.isfinite(args.max_skew_ms) or args.max_skew_ms <= 0:
        raise ValueError('Invalid pairing thresholds')
    root = new_run('capture')
    report = {'schema': 'tabletop-camera-diagnostics-v1', 'ok': False,
              'motion_sent': False, 'robot_state_recorded': False,
              'timing_basis': 'host_receipt_monotonic; not exposure synchronization',
              'geometry_qualified': False, 'zed_depth_enabled': False,
              'max_receipt_skew_ms': args.max_skew_ms,
              'minimum_pair_fraction': args.minimum_pair_fraction}
    processes, logs = {}, []
    state_process = None
    try:
        if args.record_state:
            if not os.environ.get('FR3_ROBOT_HOST'):
                raise ValueError('Set FR3_ROBOT_HOST for read-only robot recording')
            reader = args.native_dir / 'fr3_read_state'
            before = subprocess.run([str(reader), '--all'], capture_output=True, text=True,
                                    check=True, timeout=10)
            write_json(root / 'robot_before.json', json.loads(before.stdout))
            log = (root / 'state.log').open('w')
            logs.append(log)
            state_process = subprocess.Popen(
                [str(args.native_dir / 'fr3_record_state'), str(root)], stdout=log, stderr=subprocess.STDOUT)
            deadline = time.monotonic() + 10
            while not (root / 'state_ready').exists():
                if state_process.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError('Read-only robot recorder not ready; inspect state.log')
                time.sleep(.02)
        for source, binary in binaries.items():
            directory = root / source
            directory.mkdir()
            log = (root / f'{source}.log').open('w')
            logs.append(log)
            serial = os.environ.get('FR3_D405_SERIAL' if source == 'd405' else 'FR3_ZED_SERIAL', '')
            processes[source] = subprocess.Popen(
                [str(binary.resolve()), str(directory), serial, str(args.frames),
                 '--sequence', str(root / 'START')], stdout=log, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + 35
        while not all((root / source / 'ready').exists() for source in processes):
            if any(process.poll() is not None for process in processes.values()):
                raise RuntimeError('Camera exited before readiness; inspect per-camera logs')
            if time.monotonic() > deadline:
                raise TimeoutError('Camera readiness timed out')
            time.sleep(.02)
        (root / 'START').touch(exist_ok=False)
        deadline = time.monotonic() + 30 + args.frames * 2
        while any(process.poll() is None for process in processes.values()):
            if any(process.poll() not in (None, 0) for process in processes.values()):
                raise RuntimeError('Camera capture failed; inspect per-camera logs')
            if time.monotonic() > deadline:
                raise TimeoutError('Camera capture timed out')
            time.sleep(.02)
        if any(process.returncode != 0 for process in processes.values()):
            raise RuntimeError('Camera capture failed')
        if state_process is not None:
            (root / 'STOP_STATE').touch()
            if state_process.wait(timeout=10) != 0:
                raise RuntimeError('Robot state recording failed; inspect state.log')
            after = subprocess.run([str(reader), '--all'], capture_output=True, text=True,
                                   check=True, timeout=10)
            write_json(root / 'robot_after.json', json.loads(after.stdout))
        metadata = {key: load_metadata(root / key, key) for key in processes}
        # Decode every saved frame, not only the last successful snapshot.
        report['cameras'] = {}
        for source, meta in metadata.items():
            contrasts, valid_depth = [], []
            for index in range(meta['frames']):
                frame = load_frame(root / source, source, index, meta)
                contrasts.append(float(frame.rgb.std()))
                if frame.depth_m is not None:
                    valid_depth.append(float(np.isfinite(frame.depth_m).mean()))
            stamps = [sample['host_received_monotonic_ns'] for sample in meta['samples']]
            report['cameras'][source] = {
                'frames': meta['frames'], 'minimum_rgb_std': min(contrasts),
                'receipt_fps': (len(stamps) - 1) * 1e9 / (stamps[-1] - stamps[0]),
                'valid_depth_fraction_mean': float(np.mean(valid_depth)) if valid_depth else None,
            }
        pairs = pair_receipts(metadata['d405']['samples'], metadata['zed']['samples'], args.max_skew_ms)
        write_json(root / 'pairs.json', {'timing_basis': report['timing_basis'], 'pairs': pairs})
        report['paired_frames'] = len(pairs)
        report['pair_fraction'] = len(pairs) / max(meta['frames'] for meta in metadata.values())
        report['maximum_receipt_skew_ms'] = max((pair['receipt_skew_ms'] for pair in pairs), default=None)
        if args.record_state:
            from tabletop_pick.recording import associate_states
            rows = [json.loads(line) for line in (root / 'arm_states.jsonl').read_text().splitlines()]
            links, stats = associate_states(rows, pairs, metadata['d405']['samples'], metadata['zed']['samples'])
            write_json(root / 'image_states.json', {'timing_basis': report['timing_basis'], 'pairs': links})
            report.update(robot_state_recorded=True, robot=stats, reference_label=args.label,
                          action_labels_available=False, control_commands_sent=False,
                          gripper_sampling='before/after only; timestamps are independent')
        if pairs:
            pair = pairs[len(pairs) // 2]
            frames = {key: load_frame(root / key, key, pair[f'{key}_index'], metadata[key])
                      for key in processes}
            images = policy_images(frames['d405'], frames['zed'])
            np.savez_compressed(root / 'policy_images.npz', **images)
            for key, frame in frames.items():
                if not cv2.imwrite(str(root / f'{key}_preview.png'), cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR)):
                    raise RuntimeError('Could not save preview')
            write_json(root / 'preview_pair.json', pair)
        report['ok'] = bool(report['pair_fraction'] >= args.minimum_pair_fraction and
                            all(row['minimum_rgb_std'] > 1 for row in report['cameras'].values()) and
                            report['cameras']['d405']['valid_depth_fraction_mean'] > 0)
        if args.record_state:
            report['ok'] = report['ok'] and report['robot']['stationary_reference_qualified']
    except Exception as error:
        report['error'] = f'{type(error).__name__}: {error}'
    finally:
        if state_process is not None and state_process.poll() is None:
            (root / 'STOP_STATE').touch()
            try:
                state_process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                state_process.terminate()
                try:
                    state_process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    state_process.kill()
                    state_process.wait()
        for process in processes.values():
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
        for log in logs:
            log.close()
        write_json(root / 'report.json', report)
    print(json.dumps({'report': str(root / 'report.json'), **report}, indent=2))
    return 0 if report['ok'] else 1


def smoke(args):
    os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
    from serl_launcher.utils.tensorflow_utils import configure_tensorflow_cpu
    configure_tensorflow_cpu()
    from experiments.mappings import CONFIG_MAPPING
    from tabletop_pick.env import pack_observation, STATE_FIELDS
    from serl_launcher.data.memory_efficient_replay_buffer import MemoryEfficientReplayBuffer

    config = CONFIG_MAPPING['fr3_tabletop_pick']()
    env = config.get_environment(fake_env=True)
    images = {key: np.full((1, 128, 128, 3), 20 + i * 70, np.uint8)
              for i, key in enumerate(config.image_keys + config.classifier_keys)}
    obs = pack_observation([.4, 0, .3], np.eye(3), np.zeros(6), np.zeros(6), .06,
                           [.42, .01, .25], images)
    if not env.observation_space.contains(obs):
        raise ValueError('Packed observation does not match declared space')
    replay = MemoryEfficientReplayBuffer(env.observation_space, env.action_space, capacity=32,
                                       pixel_keys=tuple(config.image_keys), include_grasp_penalty=True)
    for index in range(8):
        replay.insert(dict(observations=obs, actions=np.zeros(7, np.float32),
                           next_observations=obs, rewards=0., masks=1.,
                           dones=index == 7, grasp_penalty=0.))
    batch = replay.sample(2)
    report = {'ok': True, 'synthetic': True, 'hardware_opened': False,
              'schema': env.schema_id, 'state_fields': STATE_FIELDS,
              'action_shape': list(env.action_space.shape),
              'image_keys': config.image_keys, 'classifier_keys': config.classifier_keys,
              'sampled_action_shape': list(batch['actions'].shape), 'agent_update_tested': False}
    if args.agents:
        import jax
        from serl_launcher.utils.launcher import make_bc_agent, make_sac_pixel_agent_hybrid_single_arm
        from serl_launcher.utils.offline_training import parameter_delta
        report['agents'] = {}
        for name, factory in [('bc', make_bc_agent), ('sac', make_sac_pixel_agent_hybrid_single_arm)]:
            agent = factory(seed=0, sample_obs=obs, sample_action=np.zeros(7, np.float32),
                            image_keys=config.image_keys, encoder_type=config.encoder_type)
            updated, metrics = agent.update(batch)
            delta = parameter_delta(agent.state.params, updated.state.params)
            action = np.asarray(updated.sample_actions(obs, seed=jax.random.PRNGKey(1)))
            if not delta > 0 or action.shape != (7,) or not np.isfinite(action).all():
                raise ValueError(f'{name} update/action failed')
            if not all(np.isfinite(np.asarray(value)).all() for value in jax.tree_util.tree_leaves(metrics)):
                raise ValueError(f'{name} update produced nonfinite metrics')
            report['agents'][name] = {'parameter_delta': delta, 'action_shape': list(action.shape)}
        report['agent_update_tested'] = True
    root = new_run('smoke')
    write_json(root / 'report.json', report)
    print(json.dumps({'report': str(root / 'report.json'), **report}, indent=2))
    return 0


def inspect_capture(args):
    """Save explicitly supplied visual-review ROIs, not automatic detections."""
    root = args.capture_dir.resolve()
    pair = json.loads((root / 'preview_pair.json').read_text())
    output = new_run('inspection')
    report = {'source_capture': str(root), 'pair': pair,
              'annotation_source': 'explicit_visual_review_roi',
              'target': 'mineral water bottle', 'robot_pose_available': False,
              'automatic_detection_validated': False, 'regions': {}}
    for source, roi in [('d405', args.d405_roi), ('zed', args.zed_roi)]:
        frame = load_frame(root / source, source, pair[f'{source}_index'])
        crop_rgb(frame.rgb, roi)  # Validate against the actual image size.
        x0, y0, x1, y1 = roi
        region = {'roi_xyxy': roi, 'frame_index': frame.index}
        if frame.depth_m is not None:
            depth = frame.depth_m[y0:y1, x0:x1]
            valid = depth[np.isfinite(depth)]
            region['valid_depth_fraction'] = float(np.isfinite(depth).mean())
            region['depth_p10_p50_p90_m'] = np.percentile(valid, [10, 50, 90]).tolist() if len(valid) else None
            region['interpretation'] = 'ROI statistics only; may mix bottle, background and invalid stereo matches'
        report['regions'][source] = region
        bgr = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR)
        cv2.rectangle(bgr, (x0, y0), (x1 - 1, y1 - 1), (0, 255, 255), 2)
        cv2.putText(bgr, 'Visual-review ROI (not robot coordinates)', (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 255, 255), 2)
        if not cv2.imwrite(str(output / f'{source}_roi.png'), bgr):
            raise RuntimeError('Could not save inspection image')
    write_json(output / 'inspection.json', report)
    print(json.dumps({'report': str(output / 'inspection.json'), **report}, indent=2))
    return 0


def status(args):
    path = args.config
    if not path.is_file():
        path = ROOT / 'configs/fr3_tabletop_pick/task.example.json'
    config = json.loads(path.read_text())
    route = config.get('approach', 'local_image_servo')
    missing = ['qualified live grasp environment/control backend', 'validated grasp/height reference']
    required = {
        'workspace': ('minimum_m', 'maximum_m'),
        'gripper': ('open_width_m', 'force_n', 'speed_m_s'),
    }
    if route == 'local_image_servo':
        required['local_servo'] = ('reference_capture', 'jacobian_validation')
        missing.append('measured small-motion response and local image-to-motion mapping')
    else:
        required['calibration'] = ('id', 'base_T_zed_left', 'EE_T_d405', 'EE_T_TCP')
        missing.append('camera/robot exposure-time mapping for moving 3D localization')
    for section, fields in required.items():
        missing.extend(f'{section}.{key}' for key in fields if config.get(section, {}).get(key) is None)
    payload_status = config['onsite'].get('payload_status', '')
    if payload_status != 'verified' and not payload_status.startswith('assumed_by_user'):
        missing.append('payload verification evidence (user assumption is recorded separately)')
    if not config['onsite'].get('stop_behavior_verified'):
        missing.append('onsite stop behavior verification')
    print(json.dumps({'config': str(path), 'target': config['target'],
                      'onsite': config['onsite'], 'approach': route, 'motion_available': False,
                      'scope': 'Autonomous grasp/learner readiness; separately reviewed diagnostic probes are recorded in runs',
                      'motion_blockers': missing}, indent=2))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    record = sub.add_parser('capture', help='Read-only simultaneous D405/ZED recording')
    record.add_argument('--native-dir', type=Path, default=ROOT / 'runs/fr3_bottle/native')
    record.add_argument('--frames', type=int, choices=range(2, 301), default=45, metavar='2..300')
    record.add_argument('--max-skew-ms', type=float, default=75.)
    record.add_argument('--minimum-pair-fraction', type=float, default=.8)
    record.add_argument('--record-state', action='store_true', help='Record read-only arm stream and qualify a stopped reference')
    record.add_argument('--label', default='observation', help='Reference name; no automatic motion or replay')
    check = sub.add_parser('smoke', help='Synthetic spaces/replay check; no devices')
    check.add_argument('--agents', action='store_true', help='Also update BC and hybrid SAC once')
    inspect = sub.add_parser('inspect', help='Record visual-review regions in a saved capture')
    inspect.add_argument('--capture-dir', type=Path, required=True)
    inspect.add_argument('--d405-roi', type=int, nargs=4, required=True, metavar=('X0', 'Y0', 'X1', 'Y1'))
    inspect.add_argument('--zed-roi', type=int, nargs=4, required=True, metavar=('X0', 'Y0', 'X1', 'Y1'))
    state = sub.add_parser('status', help='List missing live-control prerequisites without connecting')
    state.add_argument('--config', type=Path, default=ROOT / 'configs/local/fr3_tabletop_pick.json')
    args = parser.parse_args()
    return {'capture': capture, 'smoke': smoke, 'inspect': inspect_capture, 'status': status}[args.command](args)


if __name__ == '__main__':
    raise SystemExit(main())
