#!/usr/bin/env python3
"""Collect targeted A-station BC supervision and evaluate frozen checkpoints."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import pickle
import shutil

os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')

import numpy as np
from scipy.spatial.transform import Rotation

from nubelax.policy_schema import fixture_transform
from nubelax_sim.dual_usb import DEFAULT_CONFIG, DualUSBEnv, pose_action
from nubelax_sim.episode_data import (
    EpisodeRecorder, atomic_write, load_episode, sha256, transitions, write_json,
)
from nubelax_sim.usb_online import USBScriptedProvider


def now():
    return datetime.now(timezone.utc).isoformat()


def fixed_options(seed):
    rng = np.random.default_rng(seed)
    angle, radius = rng.uniform(-np.pi, np.pi), rng.uniform(0, .002)
    return dict(fixed_scene=True, tip_offset=[radius * np.cos(angle), radius * np.sin(angle), 0.],
                orientation_offset=[0., 0., 0.])


def load_agent(checkpoint, env):
    from serl_launcher.utils.tensorflow_utils import configure_tensorflow_cpu
    configure_tensorflow_cpu()
    from serl_launcher.utils.launcher import make_bc_agent
    from serl_launcher.utils.offline_training import restore_snapshot
    checkpoint = checkpoint.resolve()
    metadata = json.loads((checkpoint / 'metadata.json').read_text())
    config = metadata['config']
    manifest_path = Path(config['train']['path']).parent / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    if (config['kind'] != 'bc' or config['exp_name'] != 'usb_dual_a'
            or manifest['config_sha256'] != env.config_sha256
            or sha256(manifest_path) != config['train']['dataset_manifest_sha256']):
        raise ValueError('BC checkpoint/data/physics contract mismatch')
    obs = {k: np.zeros(s.shape, s.dtype) for k, s in env.observation_space.spaces.items()}
    agent = make_bc_agent(config['seed'], obs, np.zeros(6, np.float32),
                          image_keys=config['image_keys'], encoder_type=config['encoder_type'],
                          proprioception=config.get('proprioception'), loss=config['bc_loss'],
                          dropout_rate=config['dropout_rate'], learning_rate=config['learning_rate'],
                          decay_steps=config['decay_steps'], image_augmentation=config['image_augmentation'])
    state, _ = restore_snapshot(checkpoint, agent.state)
    return agent.replace(state=state), manifest


def check_seeds(seeds):
    reserved = set()
    for path in Path('runs').rglob('seed_manifest.json'):
        doc = json.loads(path.read_text())
        for key in ('gate', 'collection_attempts', 'reserved_final_evaluation', 'development'):
            values = doc.get(key, [])
            if isinstance(values, list) and all(isinstance(v, int) for v in values):
                reserved.update(values)
    if len(set(seeds)) != len(seeds) or set(seeds) & reserved:
        raise ValueError('Seed range overlaps recorded collection/evaluation seeds')


def save_export(root, split, data, offsets):
    path = root / f'bc_{split}.pkl'
    atomic_write(path, lambda stream: pickle.dump(data, stream, protocol=pickle.HIGHEST_PROTOCOL))
    return dict(file=path.name, sha256=sha256(path), transitions=len(data), episodes=offsets)


def export_supervision(root, report):
    exports = {}
    for split in ('train', 'validation', 'test'):
        data, offsets = [], []
        for row in report['episodes']:
            if row['split'] != split or not row['succeed']:
                continue
            arrays = load_episode(root / row['file'])
            selected = (np.ones(len(arrays['rewards']), dtype=bool) if row['category'] == 'full_expert'
                        else arrays['has_intervention'])
            start = len(data)
            for index, transition in enumerate(transitions(arrays)):
                if selected[index]:
                    # Each labeled pair is independent: never infer pixel continuity across a filtered prefix.
                    transition['dones'] = True
                    data.append(transition)
            if len(data) > start:
                offsets.append(dict(episode_id=row['episode_id'], start=start, stop=len(data),
                                    source_indices=np.flatnonzero(selected).tolist()))
        if not data:
            raise ValueError(f'No successful supervision for {split}')
        exports[split] = save_export(root, split, data, offsets)
    return exports


def collect(args):
    if args.per_category < 10 or args.per_category % 10:
        raise ValueError('per-category must be a positive multiple of ten')
    root = args.output.resolve()
    seeds = list(range(args.seed_base, args.seed_base + 2 * args.per_category))
    check_seeds(seeds)
    env = DualUSBEnv(target_port='A')
    agent, old_manifest = load_agent(args.checkpoint, env)
    if set(seeds) & {r['seed'] for r in old_manifest['episodes']}:
        raise ValueError('Collection overlaps old data')
    root.mkdir(parents=True, exist_ok=False)
    (root / 'episodes').mkdir()
    shutil.copy2(DEFAULT_CONFIG, root / 'config.json')
    write_json(root / 'seed_manifest.json', dict(collection_attempts=seeds))
    report = dict(status='running', format='sim-dataset-v1', created_utc=now(),
                  source='privileged full demos and scripted correction of frozen local BC',
                  synthetic=True, human_participated=False, target_port='A',
                  schema=env.schema_id, task_version=env.config['version'],
                  config_sha256=env.config_sha256, checkpoint=str(args.checkpoint.resolve()),
                  checkpoint_sha256=sha256(args.checkpoint / 'state.msgpack'),
                  source_sha256=sha256(__file__), episodes=[])
    write_json(root / 'protocol.json', dict(report, per_category=args.per_category,
        reset='fixed sockets/zero tilt/uniform radius 0..2mm',
        takeover='scheduled step 60/72/84, or depth >= 0 and lateral > 0.35mm after step 45',
        export='full expert actions or executed scripted correction only; no BC prefix labels'))
    try:
        for category_index, category in enumerate(('full_expert', 'bc_correction')):
            for index in range(args.per_category):
                seed = args.seed_base + category_index * args.per_category + index
                split = 'validation' if index % 10 == 8 else 'test' if index % 10 == 9 else 'train'
                options = fixed_options(seed)
                obs, info = env.reset(seed=seed, options=options)
                recorder = EpisodeRecorder(obs, info, dict(
                    provider=category, privileged_policy=category == 'full_expert',
                    synthetic=True, human_participated=False, reset_options=options,
                    config_sha256=env.config_sha256, task_version=env.config['version']))
                expert, takeover, events = USBScriptedProvider(), None, []
                phase, retract_xy = 'policy', None
                for step in range(env.local_episode_steps):
                    geometry = env.geometry()
                    if category == 'full_expert':
                        proposed = expert.action(env)
                        phase = 'insert' if expert.inserting else 'align'
                    else:
                        proposed = np.asarray(agent.sample_actions(obs, argmax=True))
                        near_misaligned = (step >= 45 and geometry['depth_m'] >= 0
                                           and geometry['lateral_m'] > .00035)
                        if takeover is None and (near_misaligned or step >= 60 + 12 * (index % 3)):
                            takeover = step
                            phase = 'retract' if geometry['lateral_m'] > .00012 else 'align'
                            retract_xy = np.asarray(geometry['tip_fixture'][:2])
                            events.append(dict(event='takeover_start', step=step,
                                timestamp_ns=info['observation_timestamp_ns'], geometry=geometry,
                                source='scripted', synthetic=True, reason='misaligned' if near_misaligned else 'scheduled'))
                        if takeover is not None:
                            if phase == 'retract' and geometry['depth_m'] <= -.0095:
                                phase = 'align'
                            if phase == 'retract':
                                frame = fixture_transform(env.target_config)
                                target = frame[:3, 3] + frame[:3, :3] @ [*retract_xy, env.config['peg_length'] + .01]
                                rotation = frame[:3, :3] @ Rotation.from_euler('x', np.pi).as_matrix()
                                correction = pose_action(env.physics, target, rotation, translation_speed=.3)
                            else:
                                correction = expert.action(env)
                                phase = 'insert' if expert.inserting else 'align'
                            env.set_intervention(correction, source='scripted')
                    obs, reward, terminal, truncated, info = env.step(proposed)
                    recorder.append(proposed, obs, reward, terminal, truncated, info, phase)
                    if terminal or truncated:
                        break
                if takeover is not None:
                    events.append(dict(event='takeover_end', step=step + 1,
                        timestamp_ns=info['observation_timestamp_ns'], source='scripted', synthetic=True))
                path = Path('episodes') / f'{seed}.npz'
                arrays = recorder.finish(root / path)
                row = dict(episode_id=info['episode_id'], seed=seed, split=split, category=category,
                           file=str(path), sha256=sha256(root / path), steps=step + 1,
                           succeed=bool(info['succeed']), reason=info['termination_reason'],
                           corrections=int(arrays['has_intervention'].sum()), events=events,
                           geometry=info['geometry'], peak_force_N=float(info['peak_force']))
                report['episodes'].append(row)
                print(json.dumps({k: row[k] for k in ('seed', 'split', 'category', 'steps', 'succeed', 'reason', 'corrections')}), flush=True)
                progress = root / 'progress.tmp.json'
                write_json(progress, report)
                progress.replace(root / 'progress.json')
        report['bc_exports'] = export_supervision(root, report)
        report['splits'] = {s: [r['episode_id'] for r in report['episodes'] if r['split'] == s]
                            for s in ('train', 'validation', 'test')}
        report['status'] = 'passed'
    finally:
        env.close()
        report['completed_utc'] = now()
        write_json(root / 'manifest.json', report)


def mix(args):
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    manifests = [json.loads((p / 'manifest.json').read_text()) for p in args.datasets]
    for doc in manifests:
        if doc['status'] != 'passed' or doc['config_sha256'] != sha256(DEFAULT_CONFIG) or doc['target_port'] != 'A':
            raise ValueError('Require passed A datasets with matching physics')
    ids = [r['episode_id'] for doc in manifests for r in doc['episodes']]
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate source episodes')
    report = dict(status='passed', created_utc=now(), target_port='A', config_sha256=sha256(DEFAULT_CONFIG),
        schema=manifests[0]['schema'], task_version=manifests[0]['task_version'],
        source_datasets=[dict(path=str(p.resolve()), sha256=sha256(p / 'manifest.json')) for p in args.datasets],
        episodes=[dict(r, file=str((p / r['file']).resolve())) for p, doc in zip(args.datasets, manifests)
                  for r in doc['episodes']], bc_exports={})
    for split in ('train', 'validation', 'test'):
        data, offsets = [], []
        for directory, doc in zip(args.datasets, manifests):
            entry = doc['bc_exports'][split]
            path = directory / entry['file']
            if sha256(path) != entry['sha256']:
                raise ValueError('Source export changed')
            with path.open('rb') as stream:
                incoming = pickle.load(stream)
            base = len(data)
            offsets.extend(dict(e, start=e['start'] + base, stop=e['stop'] + base) for e in entry['episodes'])
            data.extend(incoming)
        report['bc_exports'][split] = save_export(root, split, data, offsets)
    write_json(root / 'manifest.json', report)
    print(json.dumps({s: e['transitions'] for s, e in report['bc_exports'].items()}), flush=True)


def evaluate(args):
    root = args.output.resolve()
    conditions = [('original', args.original_episodes, args.seed_base),
                  ('fixed_small', args.fixed_episodes, args.seed_base + args.original_episodes)]
    seeds = [s for _, n, start in conditions for s in range(start, start + n)]
    check_seeds(seeds)
    root.mkdir(parents=True, exist_ok=False)
    (root / 'episodes').mkdir()
    policies = [value.split('=', 1) for value in args.policy]
    if len({name for name, _ in policies}) != len(policies):
        raise ValueError('Policy names must be unique')
    protocol = dict(created_utc=now(), source_sha256=sha256(__file__), no_interventions=True,
        config_sha256=sha256(DEFAULT_CONFIG), conditions={c: list(range(s, s + n)) for c, n, s in conditions},
        policies={name: dict(checkpoint=str(Path(path).resolve()), state_sha256=sha256(Path(path) / 'state.msgpack'),
                            metadata_sha256=sha256(Path(path) / 'metadata.json')) for name, path in policies})
    write_json(root / 'protocol.json', protocol)
    write_json(root / 'seed_manifest.json', {args.seed_role: seeds})
    env = DualUSBEnv(target_port='A')
    rows, initial_hashes = [], {}
    try:
        for name, checkpoint in policies:
            agent, manifest = load_agent(Path(checkpoint), env)
            if set(seeds) & {r['seed'] for r in manifest['episodes']}:
                raise ValueError('Evaluation overlaps dataset')
            for condition, count, start in conditions:
                for index, seed in enumerate(range(start, start + count)):
                    options = None if condition == 'original' else fixed_options(seed)
                    obs, info = env.reset(seed=seed, options=options)
                    import hashlib
                    digest = hashlib.sha256(b''.join(obs[k].tobytes() for k in sorted(obs))).hexdigest()
                    key = condition, seed
                    if key in initial_hashes and initial_hashes[key] != digest:
                        raise AssertionError('Paired policy initial observations differ')
                    initial_hashes[key] = digest
                    recorder = EpisodeRecorder(obs, info, dict(provider=name, privileged_policy=False,
                        checkpoint=str(Path(checkpoint).resolve()), synthetic=True, human_participated=False,
                        reset_options=options, config_sha256=env.config_sha256, task_version=env.config['version']))
                    for step in range(env.local_episode_steps):
                        action = np.asarray(agent.sample_actions(obs, argmax=True))
                        obs, reward, terminal, truncated, info = env.step(action)
                        if info['intervention_source'] != 'none':
                            raise AssertionError('Unexpected evaluation intervention')
                        recorder.append(action, obs, reward, terminal, truncated, info, 'bc')
                        if terminal or truncated:
                            break
                    path = Path('episodes') / f'{name}-{condition}-{seed}.npz'
                    arrays = recorder.finish(root / path)
                    row = dict(policy=name, condition=condition, seed=seed, steps=step + 1,
                               succeed=bool(info['succeed']), reason=info['termination_reason'],
                               file=str(path), sha256=sha256(root / path), geometry=info['geometry'],
                               peak_force_N=float(info['peak_force']), initial_observation_sha256=digest)
                    rows.append(row)
                    with (root / 'results.jsonl').open('a') as stream:
                        stream.write(json.dumps(row) + '\n')
                    print(json.dumps({k: row[k] for k in ('policy', 'condition', 'seed', 'succeed', 'reason', 'steps')}), flush=True)
                    if index == 0:
                        import imageio.v2 as imageio
                        with imageio.get_writer(root / f'{name}-{condition}.mp4', fps=20, codec='libx264', quality=8) as video:
                            for frame in range(len(arrays['obs_state'])):
                                video.append_data(np.concatenate([arrays['obs_' + k][frame, 0]
                                    for k in ('wrist_1', 'wrist_2')], axis=1))
        summary = {}
        for name, _ in policies:
            summary[name] = {}
            for condition, _, _ in conditions:
                group = [r for r in rows if r['policy'] == name and r['condition'] == condition]
                summary[name][condition] = dict(episodes=len(group), successes=sum(r['succeed'] for r in group),
                    success_rate=sum(r['succeed'] for r in group) / len(group),
                    reasons=dict(Counter(r['reason'] for r in group)), peak_force_N=max(r['peak_force_N'] for r in group))
        write_json(root / 'report.json', dict(status='completed', completed_utc=now(), summary=summary,
            episodes=rows, paired_initial_observations_equal=True, protocol_sha256=sha256(root / 'protocol.json')))
        print(json.dumps(summary), flush=True)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    collect_parser = sub.add_parser('collect')
    collect_parser.add_argument('--checkpoint', type=Path, required=True)
    collect_parser.add_argument('--output', type=Path, required=True)
    collect_parser.add_argument('--per-category', type=int, default=40)
    collect_parser.add_argument('--seed-base', type=int, default=820000000)
    mix_parser = sub.add_parser('mix')
    mix_parser.add_argument('--datasets', type=Path, nargs='+', required=True)
    mix_parser.add_argument('--output', type=Path, required=True)
    evaluate_parser = sub.add_parser('evaluate')
    evaluate_parser.add_argument('--policy', action='append', required=True, help='name=checkpoint')
    evaluate_parser.add_argument('--output', type=Path, required=True)
    evaluate_parser.add_argument('--seed-base', type=int, required=True)
    evaluate_parser.add_argument('--seed-role', choices=['development', 'reserved_final_evaluation'], required=True)
    evaluate_parser.add_argument('--original-episodes', type=int, default=20)
    evaluate_parser.add_argument('--fixed-episodes', type=int, default=50)
    args = parser.parse_args()
    {'collect': collect, 'mix': mix, 'evaluate': evaluate}[args.command](args)


if __name__ == '__main__':
    main()
