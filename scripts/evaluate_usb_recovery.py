#!/usr/bin/env python3
"""Evaluate a frozen recovery SAC checkpoint on predeclared unseen seeds."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')

import numpy as np

from evaluate_usb_p7 import evaluate_episode, load_policy, sha256, summarize, validate_seeds, write_json
from nubelax_sim.recovery import recovery_reset_options
from nubelax_sim.usb_online import DualUSBTrainingEnv


class RecoveryEvalEnv(DualUSBTrainingEnv):
    def reset(self, *, seed=None, options=None):
        return super().reset(seed=seed, options=recovery_reset_options(seed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    config = json.loads((args.run_dir / 'config.json').read_text())
    commit = json.loads((args.run_dir / 'commit.json').read_text())
    protocol = json.loads(args.protocol.read_text())
    dataset = json.loads(Path(config['prefill_manifest']).read_text())
    validate_seeds(protocol['seeds'], [r['seed'] for r in dataset['episodes']],
                   [(config['reset_seed_base'], config['reset_seed_base'] + config['actor_steps'])])
    assert config['reset_distribution'] == 'recovery'
    assert sha256(config['task_config_path']) == config['task_config_sha256'] == protocol['task_config_sha256']
    args.output.mkdir(parents=True, exist_ok=False)
    checkpoint = Path(commit['checkpoint'])
    binding = dict(kind='sac', checkpoints={'shared': dict(path=str(checkpoint),
        state_sha256=sha256(checkpoint / 'state.msgpack'),
        metadata_sha256=sha256(checkpoint / 'metadata.json'))})
    assert binding['checkpoints']['shared']['state_sha256'] == commit['state_sha256']
    write_json(args.output / 'binding.json', binding)
    env = RecoveryEvalEnv(config_path=config['task_config_path'])
    rows = []
    try:
        sample = {k: np.zeros(s.shape, s.dtype) for k, s in env.observation_space.spaces.items()}
        agents, _ = load_policy(binding, sample, config['task_config_sha256'])
        for index, seed in enumerate(protocol['seeds']):
            row = evaluate_episode(env, binding, agents, seed, args.output, video_enabled=index < 6)
            row['category'] = ('small', 'medium', 'large')[(seed // 2) % 3]
            rows.append(row)
            write_json(args.output / 'progress.json', dict(episodes=rows))
            print(json.dumps({k: row[k] for k in ('seed','station','category','succeed','reason')}), flush=True)
    finally:
        env.close()
    report = dict(status='passed' if all(r['reason'] != 'exception' for r in rows) else 'failed',
                  scope='autonomous recovery; no intervention', checkpoint=str(checkpoint),
                  protocol_sha256=sha256(args.protocol), summary=summarize(rows), episodes=rows,
                  by_category={c: summarize([r for r in rows if r['category'] == c])
                               for c in ('small', 'medium', 'large')})
    write_json(args.output / 'report.json', report)
    print(json.dumps(report['summary']), flush=True)
    if report['status'] != 'passed':
        raise RuntimeError('Evaluation had execution errors')


if __name__ == '__main__':
    main()
