#!/usr/bin/env python3
"""Record frozen BC trajectories for classifier development, with explicit episode roles."""

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--seed-manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    os.environ['MUJOCO_GL'] = 'egl'
    os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
    from serl_launcher.utils.tensorflow_utils import configure_tensorflow_cpu
    configure_tensorflow_cpu()
    from serl_launcher.utils.launcher import make_bc_agent
    from serl_launcher.utils.offline_training import restore_snapshot, sha256, write_json
    from nubelax_sim.insertion_env import NubelaXSimEnv
    from nubelax_sim.episode_data import EpisodeRecorder
    config = json.loads((args.checkpoint/'metadata.json').read_text())['config']
    if config['kind'] != 'bc' or config['exp_name'] != 'nubelax_sim':
        raise ValueError('Require an explicit NubelaX BC checkpoint')
    roles = json.loads(args.seed_manifest.read_text())['splits']
    seeds = [seed for values in roles.values() for seed in values]
    if not seeds or len(seeds) != len(set(seeds)) or set(roles) != {'train', 'validation', 'test'}:
        raise ValueError('Require disjoint seeds and explicit train/validation/test roles')
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/'episodes').mkdir()
    write_json(args.output/'seed_manifest.json', {'splits': roles, 'source_sha256': sha256(args.seed_manifest)})
    env = NubelaXSimEnv()
    records = []
    entries = {key: [] for key in roles}
    started = time.monotonic()
    report = {'status': 'failed', 'source': 'frozen_bc', 'schema': env.schema_id,
              'task_version': env.config['version'], 'config_sha256': env.config_sha256,
              'policy_checkpoint': str(args.checkpoint.resolve()),
              'policy_sha256': sha256(args.checkpoint/'state.msgpack'),
              'model_source_sha256': sha256(Path(__file__).resolve().parents[1]/'serl_robot_infra/nubelax_sim/assets/source.json'),
              'episodes': records}
    try:
        training_manifest = Path(config['train']['path']).parent/'manifest.json'
        training = json.loads(training_manifest.read_text())
        if (sha256(training_manifest) != config['train']['dataset_manifest_sha256'] or
                training['config_sha256'] != env.config_sha256 or training['schema'] != env.schema_id):
            raise ValueError('Policy training task/data provenance differs from collection environment')
        sample, _ = env.reset(seed=seeds[0])
        agent = make_bc_agent(config['seed'], sample, np.zeros(6, np.float32),
                              image_keys=config['image_keys'], encoder_type=config['encoder_type'],
                              proprioception=config.get('proprioception'), loss=config.get('bc_loss', 'nll'),
                              dropout_rate=config.get('dropout_rate', .25),
                              learning_rate=config.get('learning_rate', 3e-4), decay_steps=config.get('decay_steps', 0))
        state, _ = restore_snapshot(args.checkpoint, agent.state)
        agent = agent.replace(state=state)
        for role, role_seeds in roles.items():
            for seed in role_seeds:
                obs, info = env.reset(seed=seed)
                recorder = EpisodeRecorder(obs, info, {
                    'provider': 'frozen_bc', 'policy_sha256': report['policy_sha256'],
                    'config_sha256': env.config_sha256, 'task_version': env.config['version'],
                    'model_source_sha256': report['model_source_sha256'],
                    'privileged_policy': False, 'clock': 'simulation'})
                for step in range(200):
                    action = np.asarray(agent.sample_actions(obs, argmax=True))
                    obs, reward, terminated, truncated, info = env.step(action)
                    recorder.append(action, obs, reward, terminated, truncated, info, 'frozen_bc')
                    if terminated or truncated:
                        break
                relative = f'episodes/{info["episode_id"]}.npz'
                recorder.finish(args.output/relative)
                record = {'episode_id': info['episode_id'], 'file': relative,
                          'sha256': sha256(args.output/relative), 'seed': seed, 'steps': step+1,
                          'succeed': info['succeed'], 'stratum': info['termination_reason'],
                          'reason': info['termination_reason']}
                records.append(record)
                entries[role].append({'episode_id': record['episode_id'], 'file': relative,
                                      'observations': step+2,
                                      'positive_observation_indices': [step+1] if info['succeed'] else []})
                print(f'{role} seed={seed}: {info["termination_reason"]}', flush=True)
        write_json(args.output/'classifier_manifest.json', {'splits': entries,
                   'label_semantics': 'same-observation original full task succeed'})
        report['status'] = 'passed'
    finally:
        env.close()
        report['seconds'] = time.monotonic()-started
        write_json(args.output/'manifest.json', report)


if __name__ == '__main__':
    main()
