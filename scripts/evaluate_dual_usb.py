#!/usr/bin/env python3
"""Independent local insertion trials, paired with blacked-out RGB inputs."""

import argparse
import json
import os
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoints', type=Path, required=True, help='JSON mapping A/B to checkpoints')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--episodes', type=int, default=4, help='Trials per station and image condition')
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error('episodes must be positive')
    os.environ['MUJOCO_GL'] = 'egl'
    os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
    from serl_launcher.utils.tensorflow_utils import configure_tensorflow_cpu
    configure_tensorflow_cpu()
    from serl_launcher.utils.launcher import make_bc_agent
    from serl_launcher.utils.offline_training import restore_snapshot, sha256
    from nubelax_sim.dual_usb import DualUSBEnv

    args.output.mkdir(parents=True, exist_ok=False)
    paths = json.loads(args.checkpoints.read_text())
    results = []
    for port in 'AB':
        env = DualUSBEnv(target_port=port)
        try:
            checkpoint = Path(paths[port])
            c = json.loads((checkpoint/'metadata.json').read_text())['config']
            manifest_path = Path(c['train']['path']).parent/'manifest.json'
            manifest = json.loads(manifest_path.read_text())
            if (c['exp_name'] != 'usb_dual_'+port.lower() or manifest['target_port'] != port or
                    manifest['config_sha256'] != env.config_sha256 or
                    sha256(manifest_path) != c['train']['dataset_manifest_sha256']):
                raise ValueError('Policy, station or dataset provenance mismatch')
            seeds = range(360000000+1000*(port == 'B'), 360000000+1000*(port == 'B')+args.episodes)
            if set(seeds) & {r['seed'] for r in manifest['episodes']}:
                raise ValueError('Evaluation seeds overlap demonstration collection')
            obs, _ = env.reset(seed=seeds[0])
            agent = make_bc_agent(c['seed'], obs, np.zeros(6, np.float32), image_keys=c['image_keys'],
                encoder_type=c['encoder_type'], proprioception=c.get('proprioception'),
                loss=c['bc_loss'], dropout_rate=c['dropout_rate'], learning_rate=c['learning_rate'],
                decay_steps=c['decay_steps'], image_augmentation=c['image_augmentation'])
            state, _ = restore_snapshot(checkpoint, agent.state)
            agent = agent.replace(state=state)
            for blackout in (False, True):
                for seed in seeds:
                    obs, _ = env.reset(seed=seed)
                    for step in range(env.local_episode_steps):
                        inputs = {k: np.zeros_like(v) if blackout and k in c['image_keys'] else v
                                  for k, v in obs.items()}
                        action = np.asarray(agent.sample_actions(inputs, argmax=True))
                        obs, _, terminated, truncated, info = env.step(action)
                        if terminated or truncated:
                            break
                    row = dict(station=port, seed=seed, blackout_images=blackout, steps=step+1,
                               succeed=info['succeed'], reason=info['termination_reason'],
                               geometry=info['geometry'], peak_force_N=info['peak_force'])
                    results.append(row)
                    (args.output/'progress.json').write_text(json.dumps(results, indent=2)+'\n')
                    print(json.dumps(row), flush=True)
        finally:
            env.close()
    summary = {p: {condition: sum(r['succeed'] for r in results if r['station'] == p and
                                  r['blackout_images'] == blackout)
                   for condition, blackout in [('RGB', False), ('blackout', True)]} for p in 'AB'}
    report = dict(status='completed', trials_per_station_per_condition=args.episodes, checkpoints=paths,
                  scope='Independent randomized local insertion; separate from continuous fixed-scene demonstration',
                  summary=summary, episodes=results)
    (args.output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
