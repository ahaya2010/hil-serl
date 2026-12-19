#!/usr/bin/env python3
"""Frozen USB A/B evaluation with no intervention and physical success labels."""

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def wilson(successes, total):
    if total <= 0 or not 0 <= successes <= total:
        raise ValueError('Invalid binomial counts')
    z = 1.959963984540054
    proportion = successes / total
    scale = 1 + z*z / total
    center = (proportion + z*z / (2*total)) / scale
    radius = z * math.sqrt(proportion*(1-proportion)/total + z*z/(4*total*total)) / scale
    return [max(0., center-radius), min(1., center+radius)]


def summarize(rows):
    successes = sum(r['succeed'] for r in rows)
    forces = [r['peak_force_N'] for r in rows if r['peak_force_N'] is not None]
    times = [r['sim_seconds'] for r in rows if r['succeed']]
    reasons = dict(Counter(r['reason'] for r in rows))
    geometry_rows = [r['geometry'] for r in rows if 'geometry' in r]
    return dict(episodes=len(rows), successes=successes, success_rate=successes/len(rows),
                success_wilson95=wilson(successes, len(rows)), termination_counts=reasons,
                exception_rate=reasons.get('exception', 0)/len(rows),
                force_limit_rate=reasons.get('force_limit', 0)/len(rows),
                workspace_limit_rate=reasons.get('workspace_or_joint_limit', 0)/len(rows),
                stall_rate=reasons.get('stagnation', 0)/len(rows),
                timeout_rate=reasons.get('time_limit', 0)/len(rows),
                peak_force_max_N=max(forces) if forces else None,
                peak_force_p95_N=float(np.percentile(forces, 95)) if forces else None,
                successful_sim_seconds_mean=float(np.mean(times)) if times else None,
                final_geometry_median={key: float(np.median([g[key] for g in geometry_rows]))
                                       for key in ('depth_m', 'lateral_m', 'tilt_rad')}
                if geometry_rows else None,
                timeouts_before_socket=sum(r['reason'] == 'time_limit' and
                                          r.get('geometry', {}).get('depth_m', 1.) <= 0 for r in rows),
                intervention_steps=sum(r['intervention_steps'] for r in rows))


def validate_seeds(seeds, excluded, training_ranges):
    if not seeds or len(set(seeds)) != len(seeds) or any(type(s) is not int for s in seeds):
        raise ValueError('Seeds must be nonempty, unique integers')
    if set(seeds) & set(excluded):
        raise ValueError('Evaluation overlaps dataset or development seeds')
    if any(start <= seed <= stop for seed in seeds for start, stop in training_ranges):
        raise ValueError('Evaluation overlaps a training reset range')


def load_policy(binding, sample, task_sha):
    from serl_launcher.utils.launcher import make_bc_agent, make_sac_pixel_agent
    from serl_launcher.utils.offline_training import restore_snapshot

    agents, metadata = {}, {}
    for station, record in binding.get('checkpoints', {}).items():
        checkpoint = Path(record['path'])
        if (sha256(checkpoint/'state.msgpack') != record['state_sha256'] or
                sha256(checkpoint/'metadata.json') != record['metadata_sha256']):
            raise ValueError('Bound checkpoint changed')
        meta = json.loads((checkpoint/'metadata.json').read_text())
        config = meta['config']
        if binding['kind'] == 'sac':
            if meta.get('kind') != 'sim-sac' or config['exp_name'] != 'usb_dual_online':
                raise ValueError('Wrong SAC task or checkpoint kind')
            if config['task_config_sha256'] != task_sha:
                raise ValueError('SAC physics config differs')
            sys.path.insert(0, str(ROOT/'examples'))
            from experiments.usb_dual_online.config import TrainConfig
            experiment = TrainConfig()
            agent = make_sac_pixel_agent(config['seed'], sample, np.zeros(6, np.float32),
                                        image_keys=experiment.image_keys,
                                        encoder_type=config['encoder_type'], discount=experiment.discount)
        else:
            allowed = 'usb_dual_online' if station == 'shared' else 'usb_dual_'+station.lower()
            if config['kind'] != 'bc' or config['exp_name'] != allowed:
                raise ValueError('Wrong BC station or checkpoint kind')
            manifest = Path(config['train']['path']).parent/'manifest.json'
            if (sha256(manifest) != config['train']['dataset_manifest_sha256'] or
                    json.loads(manifest.read_text())['config_sha256'] != task_sha):
                raise ValueError('BC training provenance differs')
            agent = make_bc_agent(config['seed'], sample, np.zeros(6, np.float32),
                                  image_keys=config['image_keys'], encoder_type=config['encoder_type'],
                                  proprioception=config.get('proprioception'),
                                  loss=config.get('bc_loss', 'nll'), dropout_rate=config.get('dropout_rate', .25),
                                  learning_rate=config.get('learning_rate', 3e-4),
                                  decay_steps=config.get('decay_steps', 0),
                                  image_augmentation=config.get('image_augmentation', True))
        state, _ = restore_snapshot(checkpoint, agent.state)
        agent = agent.replace(state=state)
        first = np.asarray(agent.sample_actions(sample, argmax=True))
        second = np.asarray(agent.sample_actions(sample, argmax=True))
        np.testing.assert_array_equal(first, second)
        agents[station], metadata[station] = agent, meta
    if binding['kind'] in ('bc', 'sac') and set(agents) not in ({'shared'}, {'A', 'B'}):
        raise ValueError('Incomplete policy binding')
    return agents, metadata


def evaluate_episode(env, binding, agents, seed, output, video_enabled):
    from nubelax_sim.usb_online import USBScriptedProvider

    started = time.monotonic()
    row = dict(seed=seed, station='A' if seed % 2 == 0 else 'B', succeed=False,
               reason='exception', steps=0, peak_force_N=None, sim_seconds=0.,
               intervention_steps=0, clipped_commands=0)
    video = None
    try:
        observation, info = env.reset(seed=seed)
        initial_time = float(env.physics.data.time)
        row['randomization'] = env.randomization
        rng = np.random.default_rng(seed + 177)
        expert = USBScriptedProvider()
        if video_enabled:
            import imageio.v2 as imageio
            video = imageio.get_writer(output/f'{seed}.mp4', fps=20, codec='libx264', quality=8)
        with (output/f'{seed}.jsonl').open('x') as trace:
            for step in range(env.local_episode_steps):
                if binding['kind'] == 'random':
                    action = rng.uniform(-1, 1, 6).astype(np.float32)
                elif binding['kind'] == 'expert':
                    action = expert.action(env)
                else:
                    agent = agents.get('shared', agents.get(row['station']))
                    action = np.asarray(agent.sample_actions(observation, argmax=True))
                if action.shape != (6,) or not np.isfinite(action).all():
                    raise ValueError('Invalid policy action')
                rgb_sha = {k: hashlib.sha256(observation[k].tobytes()).hexdigest()
                           for k in ('wrist_1', 'wrist_2')}
                state = observation['state'].tolist()
                if video:
                    video.append_data(np.concatenate([observation[k][0] for k in ('wrist_1', 'wrist_2')], axis=1))
                observation, _, terminated, truncated, info = env.step(action)
                source = info['intervention_source']
                row['intervention_steps'] += int(source != 'none')
                if source != 'none':
                    raise AssertionError('Intervention detected during autonomous evaluation')
                row['clipped_commands'] += int(np.any(np.abs(action) > 1))
                row.update(steps=step+1, peak_force_N=float(info['peak_force']),
                           sim_seconds=float(env.physics.data.time)-initial_time,
                           geometry=info['geometry'])
                trace.write(json.dumps(dict(step=step, rgb_sha256=rgb_sha, state=state,
                    proposed_action=action.tolist(), executed_action=info['executed_action'].tolist(),
                    intervention_source=source, succeed=bool(info['succeed']),
                    reason=info['termination_reason'], peak_force_N=row['peak_force_N']), allow_nan=False)+'\n')
                if terminated or truncated:
                    row.update(succeed=bool(info['succeed']), reason=info['termination_reason'],
                               terminated=bool(terminated), truncated=bool(truncated))
                    break
            else:
                raise AssertionError('Environment did not terminate at its frozen horizon')
    except Exception:
        row.update(succeed=False, reason='exception', traceback=traceback.format_exc())
    finally:
        if video:
            video.close()
        row['wall_seconds'] = time.monotonic()-started
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--bindings', type=Path, required=True)
    parser.add_argument('--policy', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--development', action='store_true', help='Use separate interface-check seeds, never final seeds')
    args = parser.parse_args()
    os.environ['MUJOCO_GL'] = 'egl'
    os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
    from serl_launcher.utils.tensorflow_utils import configure_tensorflow_cpu
    configure_tensorflow_cpu()
    from nubelax_sim.usb_online import DualUSBTrainingEnv

    protocol = json.loads(args.protocol.read_text())
    bindings = json.loads(args.bindings.read_text())
    if bindings['protocol_sha256'] != sha256(args.protocol):
        raise ValueError('Protocol changed after checkpoint binding')
    if bindings.get('evaluator_sha256', sha256(__file__)) != sha256(__file__):
        raise ValueError('Evaluator changed after checkpoint binding')
    binding = bindings['policies'][args.policy]
    seeds = protocol['development_seeds'] if args.development else protocol['conditions']['L1']
    excluded = list(bindings['excluded_dataset_seeds'])
    excluded += protocol['conditions']['L1'] if args.development else protocol['development_seeds']
    validate_seeds(seeds, excluded, bindings['training_reset_ranges'])
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(status='running', policy=args.policy, policy_binding=binding,
                  protocol_sha256=sha256(args.protocol), bindings_sha256=sha256(args.bindings),
                  condition='development' if args.development else 'L1', seed_list=seeds,
                  action_mode='deterministic argmax', success_definition='physical succeed',
                  intervention='none', episodes=[])
    env = None
    started = time.monotonic()
    try:
        env = DualUSBTrainingEnv()
        if (env.config_sha256 != protocol['task_config_sha256'] or
                env.local_episode_steps != protocol['evaluation']['horizon']):
            raise ValueError('Evaluation environment differs from frozen protocol')
        sample = {k: np.zeros(s.shape, s.dtype) for k, s in env.observation_space.spaces.items()}
        agents, metadata = load_policy(binding, sample, env.config_sha256)
        report['checkpoint_metadata'] = metadata
        for index, seed in enumerate(seeds):
            row = evaluate_episode(env, binding, agents, seed, args.output, index < 2)
            report['episodes'].append(row)
            write_json(args.output/'progress.json', report)
            print(json.dumps({k: row[k] for k in ('seed', 'station', 'succeed', 'reason', 'steps', 'peak_force_N')}), flush=True)
        report['overall'] = summarize(report['episodes'])
        report['by_station'] = {p: summarize([r for r in report['episodes'] if r['station'] == p]) for p in 'AB'}
        valid = report['overall']['exception_rate'] == 0 and report['overall']['intervention_steps'] == 0
        report['status'] = 'completed' if valid else 'completed_with_errors'
        report['evaluation_valid'] = valid
        report['engineering_target_met'] = valid and report['overall']['success_rate'] >= protocol['evaluation']['engineering_target']
    except Exception:
        report.update(status='failed', traceback=traceback.format_exc())
        traceback.print_exc()
    finally:
        if env:
            env.close()
        report['wall_seconds'] = time.monotonic()-started
        write_json(args.output/'report.json', report)
    return 0 if report['status'] == 'completed' else 1


if __name__ == '__main__':
    sys.exit(main())
