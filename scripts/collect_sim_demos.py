#!/usr/bin/env python3
"""Collect atomic MuJoCo episodes, stratified splits and successful replay pickles."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exp-name', choices=['nubelax_sim'], default='nubelax_sim')
    parser.add_argument('--provider', choices=['scripted'], default='scripted')
    parser.add_argument('--negative-mode', choices=['near-miss'], default='near-miss')
    parser.add_argument('--dataset', choices=['demo', 'classifier'], default='demo')
    parser.add_argument('--successes', type=int, default=60)
    parser.add_argument('--failures', type=int, default=40)
    parser.add_argument('--max-attempts', type=int, default=500)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--split', default='0.70,0.15,0.15')
    args = parser.parse_args()
    ratios = tuple(float(v) for v in args.split.split(','))
    if args.successes < 1 or args.failures < 30 or args.max_attempts < 1 or args.seed < 0:
        parser.error('Require successes >=1, failures >=30 (six classes of >=5), max-attempts >=1, seed >=0')
    if len(ratios) != 3 or min(ratios) <= 0 or not np.isclose(sum(ratios), 1):
        parser.error('Split must contain three positive fractions summing to one')
    os.environ['MUJOCO_GL'] = 'egl'
    from nubelax_sim.insertion_env import NubelaXSimEnv, DEFAULT_CONFIG
    from nubelax_sim.demo_provider import ScriptedProvider, NEGATIVE_CASES, EXPECTED_REASONS
    from nubelax_sim.episode_data import (EpisodeRecorder, write_json, sha256, stratified_split,
                                          export_successes, jsonable)
    import imageio.v2 as imageio

    args.output.mkdir(parents=True, exist_ok=False)
    for name in ('episodes', 'attempts', 'videos'):
        (args.output / name).mkdir()
    shutil.copy2(DEFAULT_CONFIG, args.output / 'config.json')
    model_source = ROOT / 'serl_robot_infra/nubelax_sim/assets/source.json'
    shutil.copy2(model_source, args.output / 'model-source.json')
    started = time.monotonic()
    # Disjoint namespaces for gate, collection and reserved final evaluation.
    namespace = 0 if args.dataset == 'demo' else 1
    rng = np.random.default_rng(np.random.SeedSequence([args.seed, namespace]))
    seeds = rng.choice(2**31 - 1, size=args.max_attempts + 120, replace=False).tolist()
    gate_seeds, collection_seeds, reserved = seeds[:20], seeds[20:-100], seeds[-100:]
    write_json(args.output / 'seed_manifest.json', {
        'root_seed': args.seed, 'dataset': args.dataset, 'gate': gate_seeds,
        'collection_attempts': collection_seeds, 'reserved_final_evaluation': reserved,
        'reserved_usage': 'Not run or used for tuning; keep separate from P4/P7 evaluation choices',
    })
    quotas = {'success': args.successes}
    quotas.update({case: args.failures // 6 + int(i < args.failures % 6)
                   for i, case in enumerate(NEGATIVE_CASES)})
    report = {'status': 'failed', 'dataset': args.dataset, 'format': 'sim-dataset-v1',
              'started_utc': datetime.now(timezone.utc).isoformat(), 'root_seed': args.seed,
              'source': 'scripted', 'reward_mode': 'oracle', 'quotas': quotas,
              'episodes': [], 'attempts': [], 'gate': [], 'infrastructure_errors': [],
              'split_ratios': ratios, 'seed_manifest': 'seed_manifest.json',
              'schema': 'fr3-preheld-v1', 'model_source_sha256': sha256(model_source)}
    env = None
    counts = Counter()
    try:
        env = NubelaXSimEnv()
        report['config_sha256'] = env.config_sha256
        report['task_version'] = env.config['version']
        report['mujoco_version'] = env.physics.mj.__version__
        (args.output / 'scene.xml').write_text(env.physics.scene_xml)
        for seed in gate_seeds:
            provider = ScriptedProvider('success', seed)
            env.reset(seed=seed)
            for step in range(200):
                _, _, terminated, truncated, info = env.step(provider.action(env))
                if terminated or truncated:
                    break
            report['gate'].append({'seed': seed, 'steps': step + 1,
                                   'succeed': info['succeed'], 'reason': info['termination_reason']})
        gate_rate = sum(r['succeed'] for r in report['gate']) / 20
        print(f'Expert gate: {gate_rate:.0%} over 20 independent seeds', flush=True)
        if gate_rate < .9:
            raise RuntimeError('Expert gate below 90%; no dataset collection allowed')
        video_cases = set()
        for attempt, seed in enumerate(collection_seeds):
            pending = [case for case in quotas if counts[case] < quotas[case]]
            if not pending:
                break
            case = pending[0]
            provider = ScriptedProvider(case, seed)
            attempt_record = {'attempt': attempt, 'seed': seed, 'requested_case': case}
            try:
                obs, info = env.reset(seed=seed, options=provider.reset_options())
                recorder = EpisodeRecorder(obs, info, {
                    'provider': 'scripted', 'provider_parameters': provider.parameters(),
                    'requested_case': case, 'reset_options': provider.reset_options(),
                    'config_sha256': env.config_sha256, 'task_version': env.config['version'],
                    'model_source_sha256': sha256(model_source),
                    'mujoco_version': env.physics.mj.__version__,
                    'camera_calibration_reset': env.camera_calibration(),
                    'calibration_id': env.config['calibration_id'],
                    'privileged_policy': True, 'clock': 'simulation',
                    'actual_tcp_delta': 'base xyz metres and left rotation-vector radians from measured state',
                })
                for step in range(200):
                    proposed = provider.action(env)
                    obs, reward, terminated, truncated, info = env.step(proposed)
                    recorder.append(proposed, obs, reward, terminated, truncated, info, provider.phase)
                    if terminated or truncated:
                        break
                relative = f'episodes/{info["episode_id"]}.npz'
                arrays = recorder.finish(args.output / relative)
                matched = info['termination_reason'] == EXPECTED_REASONS[case]
                stratum = case if matched else 'unexpected_' + info['termination_reason']
                record = {'episode_id': info['episode_id'], 'file': relative,
                          'sha256': sha256(args.output / relative), 'seed': seed,
                          'steps': step + 1, 'succeed': info['succeed'], 'stratum': stratum,
                          'requested_case': case, 'quota_match': matched,
                          'reason': info['termination_reason'], 'geometry': info['geometry'],
                          'peak_force_N': info['peak_force'], 'provider_recoveries': provider.recoveries}
                if matched:
                    counts[case] += 1
                if stratum not in video_cases:
                    video_path = f'videos/{stratum}.mp4'
                    with imageio.get_writer(args.output / video_path, fps=20, codec='libx264', quality=8) as video:
                        for i in range(len(arrays['obs_state'])):
                            video.append_data(np.concatenate([arrays['obs_' + k][i, 0]
                                                              for k in ('wrist_1', 'wrist_2')], axis=1))
                    record['video'] = video_path
                    video_cases.add(stratum)
                report['episodes'].append(jsonable(record))
                attempt_record.update(status='completed', episode_id=info['episode_id'], quota_match=matched)
                print(f'{attempt+1}: {case} -> {info["termination_reason"]} ({step+1} steps), quotas {dict(counts)}', flush=True)
            except Exception:
                attempt_record.update(status='infrastructure_error', traceback=traceback.format_exc())
                report['infrastructure_errors'].append(attempt_record.copy())
                traceback.print_exc()
            report['attempts'].append(attempt_record)
            write_json(args.output / f'attempts/{attempt:04d}.json', attempt_record)
        records = report['episodes']
        splits = stratified_split(records, ratios, args.seed)
        write_json(args.output / 'split_manifest.json', splits)
        report['splits'] = splits
        if records:
            report['bc_exports'] = export_successes(args.output, records, splits)
        # Labels refer to observation index, including reset and terminal frame.
        # A successful episode contributes exactly one positive terminal state.
        classifier = {'label_semantics': 'succeed of the SAME observation; preceding frames remain negative',
                      'splits': {name: [] for name in splits}}
        by_id = {r['episode_id']: r for r in records}
        for name, identifiers in splits.items():
            for identifier in identifiers:
                r = by_id[identifier]
                classifier['splits'][name].append({
                    'episode_id': identifier, 'file': r['file'], 'observations': r['steps'] + 1,
                    'positive_observation_indices': [r['steps']] if r['succeed'] else [],
                })
        write_json(args.output / 'classifier_manifest.json', classifier)
        report['counts'] = dict(counts)
        report['total_transitions'] = sum(r['steps'] for r in records)
        report['status'] = ('passed' if all(counts[k] >= v for k, v in quotas.items())
                            and not report['infrastructure_errors'] else 'failed')
        if report['status'] != 'passed':
            report['failure'] = 'Quota not met within max-attempts, or infrastructure errors recorded'
    except Exception:
        report['traceback'] = traceback.format_exc()
        traceback.print_exc()
    finally:
        if env is not None:
            env.close()
        report['seconds'] = time.monotonic() - started
        write_json(args.output / 'manifest.json', report)
    print(f'Dataset {report["status"]}: {args.output}', flush=True)
    return 0 if report['status'] == 'passed' else 1


if __name__ == '__main__':
    sys.exit(main())
