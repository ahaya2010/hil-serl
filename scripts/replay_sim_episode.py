#!/usr/bin/env python3
"""Replay recorded RGB or re-simulate recorded commands without writing robot state."""

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np


def physics_replay(episode, config, window=False):
    from nubelax_sim.episode_data import load_episode
    from nubelax_sim.insertion_env import NubelaXSimEnv
    data = load_episode(episode)
    metadata = json.loads(str(data['metadata_json']))
    infos = json.loads(str(data['infos_json']))
    env = NubelaXSimEnv(config_path=config, render_backend='glfw' if window else 'egl',
                       render_mode='human' if window else 'rgb_array')
    max_state_error, max_rgb_error = 0., 0

    def compare(observation, index):
        nonlocal max_state_error, max_rgb_error
        error = float(np.max(np.abs(observation['state'] - data['obs_state'][index])))
        max_state_error = max(max_state_error, error)
        if error > 1e-5:
            raise AssertionError(f'Physical state replay differs at {index}: {error}')
        for key in ('wrist_1', 'wrist_2'):
            difference = int(np.abs(observation[key].astype(int) - data['obs_' + key][index].astype(int)).max())
            max_rgb_error = max(max_rgb_error, difference)
            if difference > 1:
                raise AssertionError(f'RGB replay differs at {index}/{key}: {difference}')

    try:
        if env.config_sha256 != metadata['config_sha256']:
            raise ValueError('Replay config differs from recording')
        obs, info = env.reset(seed=metadata['seed'], options=metadata['reset_options'])
        compare(obs, 0)
        for i, action in enumerate(data['policy_actions']):
            start = time.monotonic()
            if data['has_intervention'][i]:
                env.set_intervention(data['intervention_actions'][i], source=infos[i+1]['intervention_source'])
            obs, reward, terminated, truncated, info = env.step(action)
            compare(obs, i + 1)
            np.testing.assert_allclose(info['executed_action'], data['executed_actions'][i], atol=1e-7, rtol=0)
            if (reward != data['rewards'][i] or terminated != data['terminated'][i] or
                    truncated != data['truncated'][i] or
                    info['termination_reason'] != infos[i+1]['termination_reason'] or
                    info['observation_timestamp_ns'] != data['observation_timestamp_ns'][i+1]):
                raise AssertionError(f'Replay outcome/timing differs at {i}')
            if window:
                time.sleep(max(0, .05 - (time.monotonic() - start)))
        return {'status': 'passed', 'episode_id': metadata['episode_id'], 'steps': len(data['rewards']),
                'reason': info['termination_reason'], 'max_state_error': max_state_error,
                'max_rgb_lsb_error': max_rgb_error}
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episode', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='New directory for report and observation video')
    parser.add_argument('--physics', action='store_true', help='Also replay commands in MuJoCo and compare each frame')
    parser.add_argument('--window', action='store_true', help='Use a real-time MuJoCo window during physics replay')
    args = parser.parse_args()
    if args.window and not args.physics:
        parser.error('--window requires --physics')
    os.environ['MUJOCO_GL'] = 'glfw' if args.window else 'egl'
    from nubelax_sim.episode_data import load_episode, write_json
    import imageio.v2 as imageio
    args.output.mkdir(parents=True, exist_ok=False)
    a = load_episode(args.episode)
    with imageio.get_writer(args.output / 'observations.mp4', fps=20, codec='libx264', quality=8) as video:
        for i in range(len(a['obs_state'])):
            video.append_data(np.concatenate([a['obs_' + k][i, 0] for k in ('wrist_1', 'wrist_2')], axis=1))
    report = {'status': 'passed', 'mode': 'recorded RGB', 'frames': len(a['obs_state'])}
    if args.physics:
        report['physics'] = physics_replay(args.episode, args.episode.parent.parent / 'config.json', args.window)
    write_json(args.output / 'report.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
