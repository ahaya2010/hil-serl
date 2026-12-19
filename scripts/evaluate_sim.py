#!/usr/bin/env python3
"""Evaluate an explicit BC snapshot on a frozen, independent seed list."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--seed-manifest', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--demo-dataset', type=Path, required=True)
    parser.add_argument('--classifier-dataset', type=Path)
    parser.add_argument('--classifier-run', type=Path, help='Qualified frozen reward model; keep physical termination unchanged.')
    parser.add_argument('--evaluate-classifier-candidate', action='store_true',
                        help='Evaluate a frozen, unqualified candidate in this offline simulator only.')
    parser.add_argument('--minimum-success-rate', type=float, default=.9)
    args = parser.parse_args()
    if not 0 <= args.minimum_success_rate <= 1:
        parser.error('minimum-success-rate must be in [0,1]')
    if args.evaluate_classifier_candidate and not args.classifier_run:
        parser.error('Candidate evaluation requires an explicit classifier run')
    os.environ['MUJOCO_GL'] = 'egl'
    os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
    from serl_launcher.utils.tensorflow_utils import configure_tensorflow_cpu
    configure_tensorflow_cpu()
    import jax
    import imageio.v2 as imageio
    from serl_launcher.utils.launcher import make_bc_agent
    from serl_launcher.utils.offline_training import restore_snapshot, write_json, sha256
    from nubelax_sim.insertion_env import NubelaXSimEnv
    args.run_dir.mkdir(parents=True, exist_ok=False)
    seed_record = json.loads(args.seed_manifest.read_text())
    seeds = seed_record['seeds']
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('Evaluation seed list must be nonempty and unique')
    for dataset in (args.demo_dataset, args.classifier_dataset):
        if dataset is None:
            continue
        existing = json.loads((dataset / 'seed_manifest.json').read_text())
        used = set(existing['gate'] + existing['collection_attempts'] + existing['reserved_final_evaluation'])
        if used & set(seeds):
            raise ValueError('Evaluation overlaps data, gate or reserved final-evaluation seeds')
    meta = json.loads((args.checkpoint / 'metadata.json').read_text())
    config = meta['config']
    if config['kind'] != 'bc' or config['exp_name'] != 'nubelax_sim':
        raise ValueError('Checkpoint is not a NubelaX simulation BC policy')
    env = None
    report = {'status': 'failed', 'checkpoint': str(args.checkpoint.resolve()),
              'checkpoint_sha256': sha256(args.checkpoint / 'state.msgpack'),
              'optimizer_update': meta['step'], 'seeds': seeds,
              'seed_manifest_sha256': sha256(args.seed_manifest),
              'selection_rule': 'checkpoint selected only by offline validation MSE',
              'reward_mode': 'oracle', 'action_mode': 'deterministic distribution mode, clipped by environment',
              'episodes': [], 'clipped_commands': 0, 'total_commands': 0}
    if args.classifier_run:
        report['classifier_disagreements'] = []
    started = time.monotonic()
    classifier_labels, classifier_scores = [], []
    try:
        env = NubelaXSimEnv()
        training_manifest = args.demo_dataset / 'manifest.json'
        recorded_data = json.loads(training_manifest.read_text())
        if (sha256(training_manifest) != config['train'].get('dataset_manifest_sha256') or
                recorded_data['config_sha256'] != env.config_sha256 or
                recorded_data['schema'] != env.schema_id):
            raise ValueError('Evaluation task/data provenance differs from BC training')
        if args.classifier_run:
            from nubelax_sim.reward import load_classifier_reward, load_classifier_for_evaluation
            loader = load_classifier_for_evaluation if args.evaluate_classifier_candidate else load_classifier_reward
            env = loader(env, args.classifier_run)
            report['reward_mode'] = 'classifier_candidate_evaluation' if args.evaluate_classifier_candidate else 'classifier'
            report['classifier_run'] = str(args.classifier_run.resolve())
            report['classifier_model_id'] = env.model_id
        sample, _ = env.reset(seed=seeds[0])
        agent = make_bc_agent(config['seed'], sample, np.zeros(6, np.float32),
                              image_keys=config['image_keys'], encoder_type=config['encoder_type'],
                              proprioception=config.get('proprioception'),
                              loss=config.get('bc_loss', 'nll'), dropout_rate=config.get('dropout_rate', .25),
                              learning_rate=config.get('learning_rate', 3e-4), decay_steps=config.get('decay_steps', 0))
        state, _ = restore_snapshot(args.checkpoint, agent.state)
        agent = agent.replace(state=state)
        for index, seed in enumerate(seeds):
            observation, reset_info = env.reset(seed=seed)
            predicted_reward = 0.
            if args.classifier_run:
                classifier_labels.append(reset_info['succeed'])
                classifier_scores.append(reset_info['classifier_probability'])
                if reset_info['classifier_oracle_disagreement']:
                    report['classifier_disagreements'].append({
                        'seed': seed, 'step': 0, 'succeed': reset_info['succeed'],
                        'probability': reset_info['classifier_probability'],
                        'hold_s': reset_info['success_hold_s'], 'geometry': reset_info['geometry']})
            video = imageio.get_writer(args.run_dir / f'episode-{index}.mp4', fps=20,
                                       codec='libx264', quality=8) if index < 2 else None
            try:
                for step in range(200):
                    action = np.asarray(agent.sample_actions(observation, argmax=True))
                    if not np.isfinite(action).all():
                        raise FloatingPointError('Nonfinite BC action')
                    report['clipped_commands'] += int(np.any(np.abs(action) > 1))
                    report['total_commands'] += 1
                    observation, reward, terminated, truncated, info = env.step(action)
                    if args.classifier_run:
                        predicted_reward += reward
                        classifier_labels.append(info['succeed'])
                        classifier_scores.append(info['classifier_probability'])
                        if info['classifier_oracle_disagreement']:
                            report['classifier_disagreements'].append({
                                'seed': seed, 'step': step+1, 'succeed': info['succeed'],
                                'probability': info['classifier_probability'],
                                'hold_s': info['success_hold_s'], 'geometry': info['geometry']})
                    if video:
                        video.append_data(np.concatenate([observation[k][0] for k in config['image_keys']], axis=1))
                    if terminated or truncated:
                        break
                result = {'seed': seed, 'steps': step+1, 'succeed': info['succeed'],
                          'reason': info['termination_reason'], 'geometry': info['geometry'],
                          'peak_force_N': info['peak_force'], 'terminated': terminated, 'truncated': truncated}
                if args.classifier_run:
                    result['classifier_reward_total'] = predicted_reward
                report['episodes'].append(result)
                print(f'BC eval seed={seed}: {result["reason"]}, depth={info["geometry"]["depth_m"]:.5f}', flush=True)
            finally:
                if video:
                    video.close()
        report['success_rate'] = sum(r['succeed'] for r in report['episodes']) / len(seeds)
        report['termination_counts'] = dict(Counter(r['reason'] for r in report['episodes']))
        report['quality_gate'] = report['success_rate'] >= args.minimum_success_rate
        report['minimum_success_rate'] = args.minimum_success_rate
        if args.classifier_run:
            from serl_launcher.utils.classifier_data import confusion, rates
            report['classifier_frame_metrics'] = rates(confusion(classifier_labels, classifier_scores, env.threshold))
            report['classifier_threshold'] = env.threshold
            report['classifier_frames'] = len(classifier_labels)
            measures = report['classifier_frame_metrics']
            report['classifier_quality_gate'] = measures['precision'] >= .98 and measures['recall'] >= .9
            report['combined_quality_gate'] = report['quality_gate'] and report['classifier_quality_gate']
        report['status'] = 'passed'
    except Exception:
        report['traceback'] = traceback.format_exc()
        traceback.print_exc()
    finally:
        if env is not None:
            env.close()
        report['seconds'] = time.monotonic() - started
        write_json(args.run_dir / 'report.json', report)
    return 0 if report['status'] == 'passed' else 1


if __name__ == '__main__':
    sys.exit(main())
