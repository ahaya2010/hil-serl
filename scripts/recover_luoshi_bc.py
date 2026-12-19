#!/usr/bin/env python3
"""Re-evaluate saved BC snapshots and verify continuation without altering the run."""
import argparse
import json
import os
from pathlib import Path
import sys

os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'serl_robot_infra'), str(ROOT / 'serl_launcher')]

import numpy as np
from luoshi_mujoco import configure_jax, continuation_check, evaluate_agent, load_bc, make_buffer, simulation
from luoshi_sim.data import atomic_json, digest, load_episodes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--eval-episodes', type=int, default=50)
    args = parser.parse_args()
    source = args.run.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    config = json.loads((source / 'config.json').read_text())
    metrics = [json.loads(line) for line in (source / 'metrics.jsonl').read_text().splitlines()]
    candidates = [m for m in metrics if m['step'] > 0]
    assert candidates and all(np.isfinite(m['normalized_action_mse']) for m in candidates)
    selected = min(candidates, key=lambda m: m['normalized_action_mse'])
    final = max(candidates, key=lambda m: m['step'])
    best_path = source / 'checkpoints' / f"step_{selected['step']:08d}"
    final_path = source / 'checkpoints' / f"step_{final['step']:08d}"
    dataset = Path(config['dataset'])
    assert digest(dataset / 'manifest.json') == config['dataset_manifest_sha256']
    configure_jax()
    from serl_launcher.utils.offline_training import parameter_delta, restore_snapshot, tree_equal
    env = simulation(config['identity']['task'])
    try:
        final_agent, actual = load_bc(final_path, env)
        assert actual == config
        restored, metadata = restore_snapshot(final_path, final_agent.state)
        assert tree_equal(final_agent.state, restored)
        train = load_episodes(dataset, 'train', env.task_name)
        buffer = make_buffer(env, train)
        buffer.np_random.bit_generator.state = metadata['data_rng']
        batch = buffer.sample(64)
        continuation = continuation_check(final_agent, restored, batch)
        updated, _ = final_agent.update(batch)
        delta = parameter_delta(final_agent.state.params, updated.state.params)
        assert delta > 0
        best_agent, actual = load_bc(best_path, env)
        assert actual == config
        evaluation = evaluate_agent(best_agent, env, range(4000, 4000 + args.eval_episodes),
                                    args.output / 'evaluation', video_seed=4000)
        result = dict(status='passed', recovery_source=str(source), identity=config['identity'],
                      metrics=metrics, best_checkpoint=str(best_path), final_checkpoint=str(final_path),
                      selection='minimum persisted held-out normalized_action_mse; no test-based selection',
                      source_metrics_sha256=digest(source / 'metrics.jsonl'), exact_restore=True,
                      continuation_check=continuation, next_parameter_delta=delta, evaluation=evaluation,
                      additional_training_updates=0)
        atomic_json(args.output / 'report.json', result)
        atomic_json(args.output / 'config.json', config)
        print(json.dumps({k: result[k] for k in ('status', 'best_checkpoint', 'final_checkpoint',
                                                'additional_training_updates')}))
    finally:
        env.close()


if __name__ == '__main__':
    main()
