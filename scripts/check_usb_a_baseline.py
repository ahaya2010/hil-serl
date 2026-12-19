#!/usr/bin/env python3
"""Paired A-station expert/old-BC regression and fixed-pose small-offset check."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
import traceback

os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')

import numpy as np

from nubelax_sim.dual_usb import DEFAULT_CONFIG, DualUSBEnv
from nubelax_sim.episode_data import EpisodeRecorder, sha256, write_json
from nubelax_sim.usb_online import USBScriptedProvider


def reset_options(condition, seed):
    if condition == 'original':
        return None
    rng = np.random.default_rng(seed)
    angle = rng.uniform(-np.pi, np.pi)
    radius = rng.uniform(0, .002)
    return dict(fixed_scene=True, tip_offset=[radius*np.cos(angle), radius*np.sin(angle), 0.],
                orientation_offset=[0., 0., 0.])


def summarize(rows):
    return dict(episodes=len(rows), successes=sum(r['succeed'] for r in rows),
                success_rate=sum(r['succeed'] for r in rows)/len(rows),
                reasons=dict(Counter(r['reason'] for r in rows)),
                peak_force_N=max((r.get('peak_force_N', 0.) for r in rows), default=0.),
                median_steps=float(np.median([r['steps'] for r in rows])),
                intervention_steps=sum(r['intervention_steps'] for r in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--recovery-config', type=Path, required=True)
    parser.add_argument('--original-episodes', type=int, default=20)
    parser.add_argument('--fixed-episodes', type=int, default=50)
    parser.add_argument('--seed-base', type=int, default=819000000)
    args = parser.parse_args()
    if min(args.original_episodes, args.fixed_episodes) < 1 or args.seed_base < 0:
        parser.error('Positive episode counts and nonnegative seeds required')
    from serl_launcher.utils.tensorflow_utils import configure_tensorflow_cpu
    configure_tensorflow_cpu()
    from serl_launcher.utils.launcher import make_bc_agent
    from serl_launcher.utils.offline_training import restore_snapshot

    checkpoint = args.checkpoint.resolve()
    metadata = json.loads((checkpoint/'metadata.json').read_text())
    config = metadata['config']
    manifest_path = Path(config['train']['path']).parent/'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    if (config['exp_name'] != 'usb_dual_a' or manifest['target_port'] != 'A' or
            sha256(manifest_path) != config['train']['dataset_manifest_sha256'] or
            manifest['config_sha256'] != sha256(DEFAULT_CONFIG)):
        raise ValueError('A-station checkpoint provenance or physics mismatch')
    original = json.loads(DEFAULT_CONFIG.read_text())
    recovery = json.loads(args.recovery_config.read_text())
    horizons = [original['dual_usb']['local_episode_steps'], recovery['dual_usb']['local_episode_steps']]
    recovery['dual_usb']['local_episode_steps'] = horizons[0]
    if original != recovery:
        raise ValueError('Recovery physics differs beyond the declared episode horizon')
    conditions = [('original', args.original_episodes, args.seed_base),
                  ('fixed_small', args.fixed_episodes, args.seed_base + args.original_episodes)]
    seeds = [seed for _, count, start in conditions for seed in range(start, start+count)]
    recovery_manifest = json.loads((args.recovery_config.parent/'manifest.json').read_text())
    excluded = {r['seed'] for r in manifest['episodes'] + recovery_manifest['episodes']}
    excluded.update(range(817000000, 817000301))
    excluded.update(range(817100000, 817110001))
    excluded.update(range(818000000, 818000030))
    if set(seeds) & excluded or len(set(seeds)) != len(seeds):
        raise ValueError('Evaluation seeds overlap previous training/evaluation')
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    protocol = dict(created_utc=datetime.now(timezone.utc).isoformat(), station='A',
                    scope='Only A is active; original B geometry retained for image compatibility',
                    conditions={c:dict(seeds=list(range(start,start+n)), reset='original' if c=='original'
                        else 'fixed sockets, zero orientation perturbation, radius uniform 0..2 mm')
                        for c,n,start in conditions},
                    policies=['privileged_scripted_expert','frozen_bc'],
                    task_config=str(DEFAULT_CONFIG), task_config_sha256=sha256(DEFAULT_CONFIG),
                    recovery_config_sha256=sha256(args.recovery_config),
                    physics_equal_except_horizon=True, original_and_recovery_horizons=horizons,
                    checkpoint=str(checkpoint), state_sha256=sha256(checkpoint/'state.msgpack'),
                    metadata_sha256=sha256(checkpoint/'metadata.json'),
                    dataset_manifest_sha256=sha256(manifest_path),
                    gates=dict(fixed_small_expert_success_rate=1.0, fixed_small_bc_success_rate=.9),
                    success_criteria=original['task'], no_interventions=True,
                    source_sha256=sha256(__file__))
    write_json(root/'protocol.json', protocol)
    env = DualUSBEnv(target_port='A')
    started = time.monotonic()
    rows, pairs = [], []
    report = dict(status='failed', protocol_sha256=sha256(root/'protocol.json'))
    try:
        sample = {k:np.zeros(s.shape,s.dtype) for k,s in env.observation_space.spaces.items()}
        agent = make_bc_agent(config['seed'], sample, np.zeros(6,np.float32),
            image_keys=config['image_keys'], encoder_type=config['encoder_type'],
            proprioception=config.get('proprioception'), loss=config['bc_loss'],
            dropout_rate=config['dropout_rate'], learning_rate=config['learning_rate'],
            decay_steps=config['decay_steps'], image_augmentation=config['image_augmentation'])
        state, _ = restore_snapshot(checkpoint, agent.state)
        agent = agent.replace(state=state)
        first = np.asarray(agent.sample_actions(sample, argmax=True))
        np.testing.assert_array_equal(first, np.asarray(agent.sample_actions(sample, argmax=True)))
        for condition, count, start in conditions:
            for index, seed in enumerate(range(start, start+count)):
                initial = None
                for policy in ('expert', 'bc'):
                    row = dict(condition=condition, policy=policy, seed=seed, station='A',
                               succeed=False, reason='exception', steps=0, intervention_steps=0)
                    try:
                        options = reset_options(condition, seed)
                        obs, info = env.reset(seed=seed, options=options)
                        row.update(initial_geometry=info['geometry'], randomization=info['randomization'],
                                   initial_state_sha256=__import__('hashlib').sha256(obs['state'].tobytes()).hexdigest())
                        if initial is None:
                            initial = {k:v.copy() for k,v in obs.items()}
                        else:
                            pair = dict(condition=condition, seed=seed,
                                        state_equal=np.array_equal(initial['state'],obs['state']),
                                        rgb_max_lsb={k:int(np.abs(initial[k].astype(int)-obs[k].astype(int)).max())
                                                     for k in ('wrist_1','wrist_2')})
                            pairs.append(pair)
                            if not pair['state_equal']:
                                raise AssertionError('Paired initial robot states differ')
                        recorder = EpisodeRecorder(obs, info, dict(provider=policy,
                            privileged_policy=policy=='expert', synthetic=True, human_participated=False,
                            config_sha256=env.config_sha256, task_version=env.config['version'],
                            reset_options=options, condition=condition, checkpoint=str(checkpoint) if policy=='bc' else None))
                        expert = USBScriptedProvider()
                        for step in range(env.local_episode_steps):
                            action = expert.action(env) if policy=='expert' else np.asarray(agent.sample_actions(obs,argmax=True))
                            obs, reward, terminal, truncated, info = env.step(action)
                            if info['intervention_source'] != 'none':
                                raise AssertionError('Unexpected intervention')
                            recorder.append(action, obs, reward, terminal, truncated, info, policy)
                            row['steps'] = step+1
                            if terminal or truncated:
                                break
                        path = Path('episodes')/condition/policy/f'{seed}.npz'
                        arrays = recorder.finish(root/path)
                        row.update(succeed=bool(info['succeed']),reason=info['termination_reason'],
                                   geometry=info['geometry'],peak_force_N=float(info['peak_force']),
                                   file=str(path),sha256=sha256(root/path))
                        if index == 0:
                            import imageio.v2 as imageio
                            video_path = root/f'{condition}-{policy}.mp4'
                            with imageio.get_writer(video_path,fps=20,codec='libx264',quality=8) as video:
                                for frame in range(len(arrays['obs_state'])):
                                    video.append_data(np.concatenate([arrays['obs_'+k][frame,0]
                                        for k in ('wrist_1','wrist_2')],axis=1))
                    except Exception:
                        row['error'] = traceback.format_exc()
                    rows.append(row)
                    with (root/'results.jsonl').open('a') as stream:
                        stream.write(json.dumps(row,allow_nan=False)+'\n')
                    print(json.dumps({k:row[k] for k in ('condition','policy','seed','succeed','reason','steps')}),flush=True)
        summary = {c:{p:summarize([r for r in rows if r['condition']==c and r['policy']==p])
                      for p in ('expert','bc')} for c,_,_ in conditions}
        complete = len(rows)==2*len(seeds) and all(r['reason']!='exception' for r in rows)
        report.update(status='completed' if complete else 'failed',summary=summary,
                      gates_passed=complete and summary['fixed_small']['expert']['success_rate']==1.0
                      and summary['fixed_small']['bc']['success_rate']>=.9,
                      episodes=rows, initial_pairs=pairs)
    finally:
        env.close()
        report.update(seconds=time.monotonic()-started, completed_utc=datetime.now(timezone.utc).isoformat())
        write_json(root/'report.json',report)
    if report['status']!='completed':
        raise RuntimeError('Evaluation contained exceptions; inspect retained report')
    print(json.dumps(dict(summary=report['summary'],gates_passed=report['gates_passed'])),flush=True)


if __name__=='__main__':
    main()
