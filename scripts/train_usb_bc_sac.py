#!/usr/bin/env python3
"""A-port simulation: compatible BC-initialized SAC and labeled online recovery."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')

import numpy as np
from scipy.spatial.transform import Rotation

from improve_usb_bc import check_seeds, fixed_options, load_agent
from nubelax.policy_schema import fixture_transform
from nubelax_sim.dual_usb import DEFAULT_CONFIG, DualUSBEnv, pose_action
from nubelax_sim.episode_data import EpisodeRecorder, load_episode, sha256, transitions, write_json
from nubelax_sim.usb_online import USBScriptedProvider

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BC = ROOT / 'runs/usb-bc-improve-20261016/train-full_finetune-001/checkpoints/step_00008000'
CONDITIONS = ('fixed_small', 'original', 'recovery_small', 'recovery_medium')


def now():
    return datetime.now(timezone.utc).isoformat()


def reset_options(condition, seed):
    if condition == 'original':
        return None
    if condition == 'fixed_small':
        return fixed_options(seed)
    bounds = {'recovery_small': (.002, .004), 'recovery_medium': (.008, .012)}[condition]
    rng = np.random.default_rng(seed)
    angle, radius = rng.uniform(-np.pi, np.pi), rng.uniform(*bounds)
    return dict(tip_offset=[radius * np.cos(angle), radius * np.sin(angle), 0.],
                orientation_offset=[*rng.uniform(-.035, .035, 2), 0.])


def reset(env, condition, seed):
    # Retention uses the BC evaluation's original time limit. Recovery gets
    # time to retract and realign. Dynamics, rewards and success stay identical.
    env.local_episode_steps = 400 if condition.startswith('recovery') else 220
    return env.reset(seed=seed, options=reset_options(condition, seed))


class RecoveryController:
    """State-triggered synthetic intervention, latched until episode end."""
    def __init__(self):
        self.phase = 'policy'
        self.expert = USBScriptedProvider()
        self.events = []
        self.retract_xy = None
        self.depths = []

    def action(self, env, step, info):
        g = env.geometry()
        self.depths.append(g['depth_m'])
        reason = None
        if self.phase == 'policy':
            if g['depth_m'] > -.003 and (g['lateral_m'] > .00035 or g['tilt_rad'] > .025):
                reason = 'misaligned_near_socket'
            elif step >= 60 and max(self.depths[-30:]) - min(self.depths[-30:]) < .0004:
                reason = 'stalled_30_steps'
            elif step >= 160:
                reason = 'recovery_budget'
            if reason:
                self.phase = 'retract' if g['depth_m'] > -.0095 and g['lateral_m'] > .00012 else 'align'
                self.retract_xy = np.asarray(g['tip_fixture'][:2])
                self.events.append(dict(event='takeover_start', step=step,
                    timestamp_ns=info['observation_timestamp_ns'], reason=reason,
                    geometry=g, source='scripted', synthetic=True, human_participated=False))
        if self.phase == 'policy':
            return None
        if self.phase == 'retract' and g['depth_m'] <= -.0095:
            self.phase = 'align'
        if self.phase == 'retract':
            frame = fixture_transform(env.target_config)
            target = frame[:3, 3] + frame[:3, :3] @ [*self.retract_xy, env.config['peg_length'] + .01]
            rotation = frame[:3, :3] @ Rotation.from_euler('x', np.pi).as_matrix()
            return pose_action(env.physics, target, rotation, translation_speed=.3)
        action = self.expert.action(env)
        self.phase = 'insert' if self.expert.inserting else 'align'
        return action


def digest_transition(row):
    h = hashlib.sha256()
    for field in ('observations', 'next_observations'):
        for key in sorted(row[field]):
            h.update(np.asarray(row[field][key]).tobytes())
    for field, dtype in (('actions', np.float32), ('rewards', np.float32),
                         ('masks', np.float32)):
        h.update(np.asarray(row[field], dtype=dtype).tobytes())
    return h.hexdigest()


def make_buffer(env, capacity, seed):
    from serl_launcher.data.memory_efficient_replay_buffer import MemoryEfficientReplayBuffer
    buffer = MemoryEfficientReplayBuffer(env.observation_space, env.action_space,
        capacity=capacity, pixel_keys=('wrist_1', 'wrist_2'))
    buffer.seed(seed)
    return buffer


def source_records(directory, kind):
    manifest = json.loads((directory / 'manifest.json').read_text())
    if manifest['status'] != 'passed':
        raise ValueError('Source dataset has not passed validation')
    if manifest.get('base_config_sha256', manifest['config_sha256']) != sha256(DEFAULT_CONFIG):
        raise ValueError('Source dataset physics differs')
    if kind == 'basic':
        train = {r['episode_id'] for r in manifest['bc_exports']['train']['episodes']}
        heldout = {r['episode_id'] for split in ('validation', 'test')
                   for r in manifest['bc_exports'][split]['episodes']}
    else:
        train = set(manifest['splits']['train'])
        heldout = set(manifest['splits']['validation']) | set(manifest['splits']['test'])
    if train & heldout:
        raise ValueError('Train/heldout overlap')
    for row in manifest['episodes']:
        if row['episode_id'] not in train or row.get('port', 'A') != 'A':
            continue
        if kind == 'correction' and row['category'] != 'bc_correction':
            continue
        path = directory / row['file']
        if sha256(path) != row['sha256']:
            raise ValueError('Source episode hash mismatch')
        yield row, path


def build_replays(env, root, seed, capacity):
    basic = make_buffer(env, 16000, seed)
    recovery = make_buffer(env, 16000, seed + 1)
    correction = make_buffer(env, 16000, seed + 2)
    online = make_buffer(env, capacity * 2 + 1000, seed + 3)
    banks = dict(basic=basic, recovery=recovery, correction=correction, online=online)
    hashes = {key: set() for key in banks}
    records, seen = [], set()
    sources = [
        ('basic', ROOT / 'runs/usb-bc-improve-20261016/mixed-full-001'),
        ('recovery', ROOT / 'runs/usb-recovery-20261016/dataset-001'),
        ('correction', ROOT / 'runs/usb-bc-improve-20261016/data-001')]
    for kind, directory in sources:
        for record, path in source_records(directory, kind):
            if record['episode_id'] in seen:
                raise ValueError('Duplicated source episode')
            seen.add(record['episode_id'])
            arrays = load_episode(path)
            for i, row in enumerate(transitions(arrays)):
                bank = 'basic' if kind == 'basic' else 'recovery'
                banks[bank].insert(row)
                hashes[bank].add(digest_transition(row))
                if kind != 'basic' and arrays['has_intervention'][i]:
                    correction.insert(dict(row, dones=True))
                    hashes['correction'].add(digest_transition(row))
            records.append(dict(kind=kind, seed=record['seed'], episode_id=record['episode_id'],
                file=str(path.resolve()), sha256=record['sha256'], split='train',
                steps=len(arrays['rewards']), corrections=int(arrays['has_intervention'].sum())))
        print(json.dumps(dict(loaded=kind, episodes=len(records))), flush=True)
    write_json(root / 'replay_sources.json', dict(episodes=records,
        sources=[dict(kind=k, manifest=str(p / 'manifest.json'), sha256=sha256(p / 'manifest.json'))
                 for k, p in sources], transitions={k: int(b._is_correct_index.sum()) for k, b in banks.items()}))
    return banks, hashes, records


def sample_batch(banks, bc, size):
    import jax
    from flax.core import freeze
    parts = [banks[key].sample(size // 4) for key in ('basic', 'correction', 'recovery',
        'online' if len(banks['online']) > 1 else 'recovery')]
    batch = jax.tree_util.tree_map(lambda *x: np.concatenate(x), *parts)
    anchor_obs = banks['basic'].sample(size)['observations']
    return freeze(dict(batch, bc_observations=anchor_obs,
                       bc_actions=np.asarray(bc.sample_actions(anchor_obs, argmax=True))))


def audit_samples(banks, hashes):
    result = {}
    for key, bank in banks.items():
        if len(bank) < 2:
            continue
        batch = bank.sample(32)
        for i in range(32):
            import jax
            row = jax.tree_util.tree_map(lambda x: x[i], batch)
            if digest_transition(row) not in hashes[key]:
                raise AssertionError(f'{key}: sampled transition differs from executed source')
        result[key] = 32
    return result


def load_sac(checkpoint, env):
    from serl_launcher.utils.bc_sac import make_bc_initialized_sac
    from serl_launcher.utils.offline_training import restore_snapshot
    metadata = json.loads((checkpoint / 'metadata.json').read_text())
    config = metadata['config']
    path = Path(config['bc_checkpoint'])
    if (sha256(path / 'state.msgpack') != config['bc_state_sha256'] or
            sha256(path / 'metadata.json') != config['bc_metadata_sha256']):
        raise ValueError('Parent BC changed')
    bc, _ = load_agent(path, env)
    obs = {k: np.zeros(s.shape, s.dtype) for k, s in env.observation_space.spaces.items()}
    bc_config = json.loads((path / 'metadata.json').read_text())['config']
    sac = make_bc_initialized_sac(bc, bc_config, obs, **config['agent'])
    state, _ = restore_snapshot(checkpoint, sac.state)
    return sac.replace(state=state)


def train(args):
    import jax
    from serl_launcher.utils.bc_sac import make_bc_initialized_sac
    from serl_launcher.utils.offline_training import save_snapshot, tree_equal, parameter_delta
    if args.batch_size % 4:
        raise ValueError('batch-size must divide by four')
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    seeds = list(range(args.seed_base, args.seed_base + args.env_steps))
    check_seeds(seeds)
    write_json(root / 'seed_manifest.json', dict(collection_attempts=seeds))
    env = DualUSBEnv(target_port='A')
    bc, _ = load_agent(args.bc_checkpoint, env)
    bc_config = json.loads((args.bc_checkpoint / 'metadata.json').read_text())['config']
    obs = {k: np.zeros(s.shape, s.dtype) for k, s in env.observation_space.spaces.items()}
    settings = dict(seed=args.seed, actor_lr=args.actor_lr, critic_lr=3e-4,
                    initial_std=.02, bc_anchor_weight=args.anchor_weight)
    agent = make_bc_initialized_sac(bc, bc_config, obs, **settings)
    config = dict(kind='bc-initialized-sac-simulation-v1', created_utc=now(), target_port='A',
        bc_checkpoint=str(args.bc_checkpoint.resolve()),
        bc_state_sha256=sha256(args.bc_checkpoint / 'state.msgpack'),
        bc_metadata_sha256=sha256(args.bc_checkpoint / 'metadata.json'), agent=settings,
        config_sha256=sha256(DEFAULT_CONFIG), source_sha256=sha256(__file__),
        module_sha256=sha256(ROOT / 'serl_launcher/serl_launcher/utils/bc_sac.py'),
        policy_module_sha256=sha256(ROOT / 'serl_launcher/serl_launcher/networks/actor_critic_nets.py'),
        env_steps_budget=args.env_steps, critic_warmup=args.warmup, update_every=4,
        batch_size=args.batch_size, synthetic=True, human_participated=False,
        reward='unmodified sparse physical success',
        sampling='1/4 basic demos + 1/4 corrections + 1/4 full recovery + 1/4 online',
        teacher='frozen selected BC on full successful train trajectories only',
        curriculum='fixed/original/small/medium cycling, A only',
        checkpoint='model+optimizer+RNG; episode data saved; no mid-run resume supported')
    write_json(root / 'protocol.json', config)
    banks, hashes, records = build_replays(env, root, args.seed, args.env_steps)
    if set(seeds) & {r['seed'] for r in records}:
        raise ValueError('Online seeds overlap offline sources')
    # Compare modes on each source distribution, including correction states.
    differences = {}
    for key in ('basic', 'correction', 'recovery'):
        obs = banks[key].sample(128)['observations']
        expected = np.clip(np.asarray(bc.sample_actions(obs, argmax=True)), -1 + 1e-6, 1 - 1e-6)
        actual = np.asarray(agent.sample_actions(obs, argmax=True))
        differences[key] = float(np.max(np.abs(actual - expected)))
        if differences[key] > 2e-6:
            raise AssertionError('BC/SAC deterministic actions differ')
    write_json(root / 'initialization.json', dict(mode_max_error=differences,
        target_equals_online=tree_equal(agent.state.params, agent.state.target_params),
        replay_sample_checks=audit_samples(banks, hashes),
        variance_head='reset unused MSE-BC std head to latent std .02',
        mean_transform='atanh(clipped BC mean) then tanh Gaussian; bounded mode preserved'))
    save_snapshot(root / 'checkpoints', agent.state, dict(config=config, env_steps=0, phase='initial'))
    initial_actor = agent.state.params['modules_actor']
    initial_critic = agent.state.params['modules_critic']
    for step in range(args.warmup):
        agent, info = agent.update(sample_batch(banks, bc, args.batch_size),
                                   networks_to_update=frozenset({'critic'}))
        if (step + 1) % 100 == 0:
            record_metrics(root, agent, info, 0, 'critic_warmup')
    if not tree_equal(initial_actor, agent.state.params['modules_actor']):
        raise AssertionError('Critic warmup changed BC actor')
    write_json(root / 'warmup.json', dict(actor_unchanged=True,
        critic_max_parameter_delta=parameter_delta(initial_critic, agent.state.params['modules_critic']),
        updates=args.warmup, completed_utc=now()))
    save_snapshot(root / 'checkpoints', agent.state, dict(config=config, env_steps=0, phase='warmup'))
    rows, env_steps, joint_updates = [], 0, 0
    action_rng = jax.random.PRNGKey(args.seed + 100)
    try:
        for episode_index, seed in enumerate(seeds):
            condition = CONDITIONS[episode_index % len(CONDITIONS)]
            obs, info = reset(env, condition, seed)
            recorder = EpisodeRecorder(obs, info, dict(provider='bc_initialized_sac_with_scripted_recovery',
                privileged_policy=False, synthetic=True, human_participated=False,
                reset_options=reset_options(condition, seed), condition=condition,
                config_sha256=env.config_sha256, task_version=env.config['version']))
            controller = RecoveryController()
            for step in range(env.local_episode_steps):
                action_rng, sample_rng = jax.random.split(action_rng)
                proposed = np.asarray(agent.sample_actions(obs, seed=sample_rng))
                correction = controller.action(env, step, info)
                if correction is not None:
                    env.set_intervention(correction, source='scripted')
                next_obs, reward, terminated, truncated, info = env.step(proposed)
                recorder.append(proposed, next_obs, reward, terminated, truncated, info, controller.phase)
                row = dict(observations=obs, next_observations=next_obs,
                    actions=np.asarray(info['executed_action'], np.float32), rewards=np.float32(reward),
                    masks=np.float32(1 - terminated), dones=bool(terminated or truncated))
                banks['online'].insert(row)
                hashes['online'].add(digest_transition(row))
                if correction is not None:
                    banks['correction'].insert(dict(row, dones=True))
                    hashes['correction'].add(digest_transition(row))
                env_steps += 1
                obs = next_obs
                if env_steps % 4 == 0:
                    agent, update_info = agent.update(sample_batch(banks, bc, args.batch_size))
                    joint_updates += 1
                    if joint_updates % 50 == 0:
                        record_metrics(root, agent, update_info, env_steps, 'online')
                if terminated or truncated:
                    break
            if controller.events:
                controller.events.append(dict(event='takeover_end', step=step + 1,
                    timestamp_ns=info['observation_timestamp_ns'], reason=info['termination_reason'],
                    source='scripted', synthetic=True, human_participated=False))
            path = Path('episodes') / f'{seed}.npz'
            arrays = recorder.finish(root / path)
            row = dict(seed=seed, episode_id=info['episode_id'], condition=condition,
                file=str(path), sha256=sha256(root / path), steps=step + 1,
                succeed=bool(info['succeed']), reason=info['termination_reason'],
                corrections=int(arrays['has_intervention'].sum()), events=controller.events,
                peak_force_N=float(info['peak_force']), env_steps=env_steps)
            rows.append(row)
            with (root / 'episodes.jsonl').open('a') as stream:
                stream.write(json.dumps(row) + '\n')
            print(json.dumps({k: row[k] for k in ('seed', 'condition', 'succeed', 'reason', 'corrections', 'env_steps')}), flush=True)
            if env_steps >= args.env_steps:
                break
        checkpoint = save_snapshot(root / 'checkpoints', agent.state,
            dict(config=config, env_steps=env_steps, phase='trained', action_rng=np.asarray(action_rng).tolist()))
        write_json(root / 'report.json', dict(status='completed', completed_utc=now(),
            checkpoint=str(checkpoint), env_steps=env_steps, joint_updates=joint_updates,
            critic_warmup=args.warmup, episodes=rows,
            assisted_successes=sum(r['succeed'] for r in rows),
            unassisted_successes=sum(r['succeed'] and not r['corrections'] for r in rows),
            correction_transitions=sum(r['corrections'] for r in rows),
            final_replay_sample_checks=audit_samples(banks, hashes),
            actor_max_parameter_delta=parameter_delta(initial_actor, agent.state.params['modules_actor'])))
    finally:
        env.close()


def record_metrics(root, agent, info, env_steps, phase):
    import jax
    leaves = jax.tree_util.tree_leaves(info)
    if not all(np.isfinite(np.asarray(v)).all() for v in leaves):
        raise FloatingPointError('Nonfinite training metric')
    def convert(value):
        return {k: convert(v) for k, v in value.items()} if isinstance(value, dict) else float(np.asarray(value))
    row = dict(step=int(agent.state.step), env_steps=env_steps, phase=phase,
               metrics=convert(dict(info)), utc=now())
    with (root / 'metrics.jsonl').open('a') as stream:
        stream.write(json.dumps(row) + '\n')
    print(json.dumps(row), flush=True)


def evaluate(args):
    root = args.output.resolve()
    policies = [value.split('=', 1) for value in args.policy]
    seeds = list(range(args.seed_base, args.seed_base + len(CONDITIONS) * args.episodes))
    check_seeds(seeds)
    root.mkdir(parents=True, exist_ok=False)
    protocol = dict(created_utc=now(), no_interventions=True, episodes_per_condition=args.episodes,
        conditions=list(CONDITIONS), base_seed=args.seed_base, config_sha256=sha256(DEFAULT_CONFIG),
        source_sha256=sha256(__file__),
        policies={name: dict(checkpoint=str(Path(p).resolve()), state_sha256=sha256(Path(p) / 'state.msgpack'),
                            metadata_sha256=sha256(Path(p) / 'metadata.json')) for name, p in policies})
    write_json(root / 'protocol.json', protocol)
    write_json(root / 'seed_manifest.json', {args.seed_role: seeds})
    env = DualUSBEnv(target_port='A')
    rows, initial_hashes = [], {}
    try:
        for name, path in policies:
            path = Path(path)
            metadata = json.loads((path / 'metadata.json').read_text())
            agent = load_agent(path, env)[0] if metadata['config']['kind'] == 'bc' else load_sac(path, env)
            for c, condition in enumerate(CONDITIONS):
                for seed in seeds[c * args.episodes:(c + 1) * args.episodes]:
                    obs, info = reset(env, condition, seed)
                    digest = hashlib.sha256(b''.join(obs[k].tobytes() for k in sorted(obs))).hexdigest()
                    if (condition, seed) in initial_hashes and initial_hashes[condition, seed] != digest:
                        raise AssertionError('Paired initial observations differ')
                    initial_hashes[condition, seed] = digest
                    recorder = EpisodeRecorder(obs, info, dict(provider=name, synthetic=True,
                        human_participated=False, privileged_policy=False, condition=condition,
                        reset_options=reset_options(condition, seed), config_sha256=env.config_sha256,
                        task_version=env.config['version']))
                    for step in range(env.local_episode_steps):
                        action = np.asarray(agent.sample_actions(obs, argmax=True))
                        obs, reward, terminated, truncated, info = env.step(action)
                        if info['intervention_source'] != 'none':
                            raise AssertionError('Evaluation intervention')
                        recorder.append(action, obs, reward, terminated, truncated, info, 'policy')
                        if terminated or truncated:
                            break
                    relative = Path('episodes') / f'{name}-{condition}-{seed}.npz'
                    arrays = recorder.finish(root / relative)
                    row = dict(policy=name, condition=condition, seed=seed, steps=step + 1,
                        succeed=bool(info['succeed']), reason=info['termination_reason'],
                        geometry=info['geometry'], peak_force_N=float(info['peak_force']),
                        file=str(relative), sha256=sha256(root / relative), initial_observation_sha256=digest)
                    rows.append(row)
                    with (root / 'results.jsonl').open('a') as stream:
                        stream.write(json.dumps(row) + '\n')
                    print(json.dumps({k: row[k] for k in ('policy', 'condition', 'seed', 'succeed', 'reason')}), flush=True)
                    if seed == seeds[c * args.episodes]:
                        import imageio.v2 as imageio
                        with imageio.get_writer(root / f'{name}-{condition}.mp4', fps=20,
                                                codec='libx264', quality=8) as video:
                            for i in range(len(arrays['obs_state'])):
                                video.append_data(np.concatenate([arrays['obs_' + k][i, 0]
                                    for k in ('wrist_1', 'wrist_2')], axis=1))
        summary = {}
        for name, _ in policies:
            summary[name] = {}
            for condition in CONDITIONS:
                selected = [r for r in rows if r['policy'] == name and r['condition'] == condition]
                summary[name][condition] = dict(episodes=len(selected),
                    successes=sum(r['succeed'] for r in selected),
                    reasons=dict(Counter(r['reason'] for r in selected)),
                    peak_force_N=max(r['peak_force_N'] for r in selected))
        write_json(root / 'report.json', dict(status='completed', completed_utc=now(),
            summary=summary, episodes=rows, paired_initial_observations_equal=True,
            no_interventions=True, protocol_sha256=sha256(root / 'protocol.json')))
        print(json.dumps(summary), flush=True)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    train_parser = sub.add_parser('train')
    train_parser.add_argument('--bc-checkpoint', type=Path, default=DEFAULT_BC)
    train_parser.add_argument('--env-steps', type=int, default=6000)
    train_parser.add_argument('--warmup', type=int, default=1000)
    train_parser.add_argument('--batch-size', type=int, default=32)
    train_parser.add_argument('--seed', type=int, default=43)
    train_parser.add_argument('--actor-lr', type=float, default=3e-6)
    train_parser.add_argument('--anchor-weight', type=float, default=100.)
    eval_parser = sub.add_parser('evaluate')
    eval_parser.add_argument('--policy', action='append', required=True, help='name=checkpoint')
    eval_parser.add_argument('--episodes', type=int, default=20)
    eval_parser.add_argument('--seed-role', choices=('development', 'reserved_final_evaluation'), required=True)
    for p in (train_parser, eval_parser):
        p.add_argument('--output', type=Path, required=True)
        p.add_argument('--seed-base', type=int, required=True)
    args = parser.parse_args()
    {'train': train, 'evaluate': evaluate}[args.command](args)


if __name__ == '__main__':
    main()
