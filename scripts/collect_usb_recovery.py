#!/usr/bin/env python3
"""Collect simulated takeover recoveries; never label scripted input as human."""

import argparse
import json
import os
from pathlib import Path
import pickle
import time

os.environ.setdefault('MUJOCO_GL', 'egl')

import numpy as np
from scipy.spatial.transform import Rotation

from nubelax.policy_schema import fixture_transform
from nubelax_sim.dual_usb import DEFAULT_CONFIG, DualUSBEnv, pose_action
from nubelax_sim.episode_data import (
    EpisodeRecorder, atomic_write, load_episode, sha256, transitions, write_json,
)
from nubelax_sim.usb_online import USBScriptedProvider

RANGES = {'small': (.002, .004), 'medium': (.008, .012), 'large': (.018, .025)}


def wrong_approach(env, offset):
    frame = fixture_transform(env.target_config)
    target = frame[:3, 3] + frame[:3, :3] @ [*offset, env.config['peg_length'] - .001]
    rotation = frame[:3, :3] @ Rotation.from_euler('x', np.pi).as_matrix()
    return pose_action(env.physics, target, rotation, translation_speed=.25, rotation_speed=.15)


def export(root, records):
    """Full online episodes separately; only executed corrections enter demos."""
    exports = {}
    for split in ('train', 'validation', 'test'):
        demos, offsets = [], []
        for row in records:
            if row['split'] != split:
                continue
            arrays = load_episode(root / row['file'])
            full = list(transitions(arrays))
            path = root / 'online' / split / (row['episode_id'] + '.pkl')
            atomic_write(path, lambda f: pickle.dump(full, f, protocol=pickle.HIGHEST_PROTOCOL))
            row['online_file'] = str(path.relative_to(root))
            row['online_sha256'] = sha256(path)
            start = len(demos)
            for index, transition in enumerate(full):
                if arrays['has_intervention'][index]:
                    # Match actor_env_intvn: independent frame pairs, physical mask unchanged.
                    demos.append(dict(transition, dones=True))
            offsets.append(dict(episode_id=row['episode_id'], start=start, stop=len(demos)))
        path = root / f'corrections_{split}.pkl'
        atomic_write(path, lambda f: pickle.dump(demos, f, protocol=pickle.HIGHEST_PROTOCOL))
        exports[split] = dict(file=path.name, sha256=sha256(path),
                              transitions=len(demos), episodes=offsets)
    return exports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--per-case', type=int, default=10)
    parser.add_argument('--seed-base', type=int, default=816000000)
    args = parser.parse_args()
    if args.per_case < 1 or args.seed_base < 0:
        parser.error('Positive per-case and nonnegative seed required')
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    config = json.loads(DEFAULT_CONFIG.read_text())
    config['dual_usb']['local_episode_steps'] = 400
    write_json(root / 'config.json', config)
    report = dict(status='running', format='sim-dataset-v1', synthetic=True,
                  human_participated=False, intervention_source='scripted',
                  behavior_source='scripted deliberately misaligned approach, not a learned policy',
                  reward_source='physical geometry oracle', seed_base=args.seed_base,
                  task_version=config['version'], schema=config['schema'],
                  config_sha256=sha256(root / 'config.json'),
                  base_config_sha256=sha256(DEFAULT_CONFIG),
                  collector_sha256=sha256(__file__), episodes=[])
    started = time.monotonic()
    env = None
    try:
        for port in ('A', 'B'):
            env = DualUSBEnv(target_port=port, config_path=root / 'config.json')
            for category, bounds in RANGES.items():
                for index in range(args.per_case):
                    seed = args.seed_base + len(report['episodes'])
                    rng = np.random.default_rng(seed)
                    angle = rng.uniform(-np.pi, np.pi)
                    radius = rng.uniform(*bounds)
                    offset = radius * np.array([np.cos(angle), np.sin(angle)])
                    options = dict(tip_offset=[*offset, 0.],
                                   orientation_offset=[*rng.uniform(-.035, .035, 2), 0.])
                    obs, info = env.reset(seed=seed, options=options)
                    recorder = EpisodeRecorder(obs, info, dict(
                        synthetic=True, human_participated=False, provider='scripted simulated takeover',
                        privileged_policy=True, behavior_source=report['behavior_source'],
                        config_sha256=report['config_sha256'], task_version=config['version'],
                        category=category, active_port=port, reset_options=options,
                        camera_calibration_reset=env.camera_calibration()))
                    provider = USBScriptedProvider()
                    takeover = None
                    events = []
                    # Large errors are recognized early; small errors approach the mouth.
                    delay = int(rng.integers(12, 26)) if category == 'large' else 90
                    phase = 'misaligned_approach'
                    initial_geometry = env.geometry()
                    retract_xy = None
                    for step in range(400):
                        geometry = env.geometry()
                        proposed = wrong_approach(env, offset)
                        if takeover is None and (step >= delay or geometry['depth_m'] >= -.003):
                            takeover = step
                            phase = 'retract'
                            retract_xy = np.asarray(geometry['tip_fixture'][:2])
                            events.append(dict(event='takeover_start', step=step,
                                timestamp_ns=info['observation_timestamp_ns'],
                                reason='large_offset' if category == 'large' else 'misaligned_near_socket',
                                geometry=geometry, source='scripted', synthetic=True))
                        if takeover is not None:
                            if phase == 'retract' and geometry['depth_m'] <= -.0095:
                                phase = 'align'
                            if phase == 'retract':
                                frame = fixture_transform(env.target_config)
                                target = frame[:3, 3] + frame[:3, :3] @ [*retract_xy, config['peg_length'] + .01]
                                rotation = frame[:3, :3] @ Rotation.from_euler('x', np.pi).as_matrix()
                                correction = pose_action(env.physics, target, rotation, translation_speed=.3)
                            else:
                                correction = provider.action(env)
                                phase = 'insert' if provider.inserting else 'align'
                            env.set_intervention(correction, source='scripted')
                        obs, reward, terminated, truncated, info = env.step(proposed)
                        recorder.append(proposed, obs, reward, terminated, truncated, info, phase)
                        if terminated or truncated:
                            break
                    if takeover is not None:
                        events.append(dict(event='takeover_end', step=step + 1,
                            timestamp_ns=info['observation_timestamp_ns'], reason=info['termination_reason'],
                            source='scripted', synthetic=True))
                    relative = Path('episodes') / f'{info["episode_id"]}.npz'
                    arrays = recorder.finish(root / relative)
                    split = 'validation' if index % 10 == 8 else 'test' if index % 10 == 9 else 'train'
                    row = dict(episode_id=info['episode_id'], seed=seed, port=port, category=category,
                        split=split, file=str(relative), sha256=sha256(root / relative),
                        steps=step + 1, corrections=int(arrays['has_intervention'].sum()),
                        initial_geometry=initial_geometry, final_geometry=info['geometry'],
                        requested_offset_m=radius, succeed=info['succeed'],
                        reason=info['termination_reason'], peak_force_N=info['peak_force'], events=events)
                    report['episodes'].append(row)
                    print(json.dumps({k: row[k] for k in ('seed','port','category','steps','corrections','succeed','reason')}), flush=True)
            env.close()
            env = None
        report['bc_exports'] = export(root, report['episodes'])
        report['splits'] = {s: [r['episode_id'] for r in report['episodes'] if r['split'] == s]
                            for s in ('train', 'validation', 'test')}
        report['status'] = 'passed'
        report['successes'] = sum(r['succeed'] for r in report['episodes'])
        report['transitions'] = sum(r['steps'] for r in report['episodes'])
        report['corrections'] = sum(r['corrections'] for r in report['episodes'])
    except Exception as error:
        report.update(status='failed', error=repr(error))
        raise
    finally:
        if env is not None:
            env.close()
        report['seconds'] = time.monotonic() - started
        write_json(root / 'manifest.json', report)


if __name__ == '__main__':
    main()
