#!/usr/bin/env python3
"""Collect USB-specific privileged expert data with episode-disjoint splits."""

import argparse
import os
from pathlib import Path
import shutil
import time

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--episodes', type=int, default=160)
    parser.add_argument('--seed-base', type=int, default=210000000)
    parser.add_argument('--port', choices=['A', 'B'], help='Collect one station in the two-socket scene')
    args = parser.parse_args()
    if args.episodes < 10 or args.seed_base < 0:
        parser.error('Require at least ten episodes and a nonnegative seed')
    os.environ['MUJOCO_GL'] = 'egl'
    from nubelax_sim.usb_task import USBInsertionEnv, DEFAULT_CONFIG
    if args.port:
        from nubelax_sim.dual_usb import DualUSBEnv, DEFAULT_CONFIG
    from nubelax_sim.demo_provider import target_action
    from nubelax_sim.episode_data import EpisodeRecorder, export_successes, sha256, write_json
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'episodes').mkdir()
    shutil.copy2(DEFAULT_CONFIG, args.output / 'config.json')
    env = DualUSBEnv(target_port=args.port) if args.port else USBInsertionEnv()
    started = time.monotonic()
    report = dict(status='running', format='sim-dataset-v1', source='privileged USB expert',
                  schema=env.schema_id, config_sha256=env.config_sha256,
                  task_version=env.config['version'], episodes=[],
                  seed_base=args.seed_base, requested_episodes=args.episodes,
                  target_port=args.port)
    splits = {name: [] for name in ('train', 'validation', 'test')}
    try:
        for index in range(args.episodes):
            seed = args.seed_base + index
            obs, info = env.reset(seed=seed)
            recorder = EpisodeRecorder(obs, info, dict(
                provider='scripted USB expert', privileged_policy=True,
                config_sha256=env.config_sha256, task_version=env.config['version'],
                camera_calibration_reset=env.camera_calibration()))
            phase = 'align'
            for step in range(env.config['max_episode_steps']):
                geometry = env.geometry()
                if (geometry['lateral_m'] < .00012 and geometry['tilt_rad'] < .004
                        and geometry['depth_m'] >= -.011):
                    phase = 'insert'
                tip = [0, 0, .01 if phase == 'align' else -.009]
                action = env.expert_action(tip[2]) if args.port else target_action(env, tip, speed=.3)
                obs, reward, terminated, truncated, info = env.step(action)
                recorder.append(action, obs, reward, terminated, truncated, info, phase)
                if terminated or truncated:
                    break
            path = Path('episodes') / f'{info["episode_id"]}.npz'
            recorder.finish(args.output / path)
            row = dict(episode_id=info['episode_id'], file=str(path), sha256=sha256(args.output / path),
                       seed=seed, steps=step + 1, succeed=info['succeed'], stratum='success',
                       reason=info['termination_reason'], geometry=info['geometry'],
                       peak_force_N=info['peak_force'], randomization=info['randomization'])
            report['episodes'].append(row)
            if not info['succeed']:
                raise RuntimeError(f'Expert failed at seed {seed}: {info["termination_reason"]}')
            split = 'validation' if index % 10 == 8 else 'test' if index % 10 == 9 else 'train'
            splits[split].append(info['episode_id'])
            print(f'USB expert {index+1}/{args.episodes}: {step+1} steps, {split}', flush=True)
            progress = args.output / 'progress.tmp.json'
            write_json(progress, report)
            progress.replace(args.output / 'progress.json')
        report['splits'] = splits
        report['bc_exports'] = export_successes(args.output, report['episodes'], splits)
        report['status'] = 'passed'
        write_json(args.output / 'split_manifest.json', splits)
    except Exception as error:
        report.update(status='failed', error=repr(error))
        raise
    finally:
        env.close()
        report['seconds'] = time.monotonic() - started
        write_json(args.output / 'manifest.json', report)


if __name__ == '__main__':
    main()
