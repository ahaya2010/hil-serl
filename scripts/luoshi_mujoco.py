#!/usr/bin/env python3
"""AR5 MuJoCo dataset, BC, BC-initialized SAC and scripted intervention loop."""

import argparse
import atexit
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'serl_robot_infra'))

import numpy as np
from luoshi_sim.data import (SOURCES, atomic_json, commit_episode, digest, load_episodes,
                             record_episode, transitions)
from luoshi_sim.env import make_env, make_expert, identity


def simulation(task='dual_preheld', **kwargs):
    env = make_env(task, **kwargs)
    atexit.register(env.close)
    return env


def collect_chunk(task, output, jobs):
    """Each process owns its MuJoCo/GL context and writes unique atomic commits."""
    env = simulation(task)
    records = []
    try:
        for split, seed in jobs:
            expert = make_expert(task)
            arrays, summary = record_episode(env, seed,
                lambda obs, env, step: (expert.action(env), 'scripted_expert'))
            actual_split = split if summary['success'] else 'failed-' + split
            records.append(commit_episode(output, f'{split}-{seed}', arrays, summary, actual_split))
            print(json.dumps(dict(split=split, seed=seed, success=summary['success'],
                                  steps=summary['steps'], failure=summary['failure'])), flush=True)
            if not summary['success'] and task != 'left_cycle':
                raise RuntimeError(f'Expert failed (archive retained): {summary}')
    finally:
        env.close()
    return records


def collect_parallel(args):
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing
    args.output.mkdir(parents=True, exist_ok=args.resume_collection)
    if (args.output/'manifest.json').exists():
        raise FileExistsError('Completed datasets are immutable; choose a new output')
    jobs = [(split, seed) for split, start, count in [('train', 1000, args.episodes),
            ('validation', 2000, args.validation_episodes), ('test', 3000, args.test_episodes)]
            for seed in range(start, start+count)]
    existing = load_episodes(args.output, task=args.task)
    records = [entry for entry, _ in existing]
    del existing
    completed = {e['episode_id'] for e in records}
    if not completed <= {f'{split}-{seed}' for split, seed in jobs}:
        raise ValueError('Resume output contains episodes outside the requested seed splits')
    jobs = [(split, seed) for split, seed in jobs if f'{split}-{seed}' not in completed]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        futures = [pool.submit(collect_chunk, args.task, args.output, jobs[i::args.workers])
                   for i in range(args.workers) if jobs[i::args.workers]]
        for future in futures:
            records.extend(future.result())
    restored = load_episodes(args.output, task=args.task)
    assert len(restored) == len(records)
    records.sort(key=lambda e: e['episode_id'])
    atomic_json(args.output/'manifest.json', dict(status='passed', identity=identity(args.task), sources=SOURCES,
        episodes=records, counts={s: sum(e['summary']['steps'] for e in records if e['split'] == s)
                                 for s in ('train', 'validation', 'test')}))


def collect(args):
    if args.workers > 1 or args.resume_collection:
        return collect_parallel(args)
    args.output.mkdir(parents=True, exist_ok=False)
    env = simulation(args.task)
    records = []
    for split, start, count in [('train', 1000, args.episodes),
                                ('validation', 2000, args.validation_episodes),
                                ('test', 3000, args.test_episodes)]:
        for seed in range(start, start + count):
            expert = make_expert(args.task)
            arrays, summary = record_episode(env, seed,
                lambda obs, env, step: (expert.action(env), 'scripted_expert'))
            actual_split = split if summary['success'] else 'failed-' + split
            entry = commit_episode(args.output, f'{split}-{seed}', arrays, summary, actual_split)
            records.append(entry)
            print(json.dumps(dict(split=split, **summary)), flush=True)
            if not summary['success'] and args.task != 'left_cycle':
                env.close()
                raise RuntimeError(f'Expert failed (archive retained): {summary}')
    env.close()
    restored = load_episodes(args.output)
    assert len(restored) == len(records)
    atomic_json(args.output / 'manifest.json', dict(status='passed', identity=identity(env.task_name), sources=SOURCES,
        episodes=records, counts={s: sum(e['summary']['steps'] for e in records if e['split'] == s)
                                 for s in ('train', 'validation', 'test')}))


def configure_jax():
    from serl_launcher.utils.tensorflow_utils import configure_tensorflow_cpu
    configure_tensorflow_cpu()


def scalar_metrics(tree, prefix=''):
    result = {}
    for key, value in tree.items():
        name = f'{prefix}/{key}' if prefix else key
        if hasattr(value, 'items'):
            result.update(scalar_metrics(value, name))
        elif np.ndim(value) == 0:
            result[name] = float(value)
    return result


def continuation_check(agent, restored, batch):
    """GPU kernels may round differently after restored-array recompilation."""
    import jax
    from serl_launcher.utils.offline_training import tree_equal
    next_a, _ = agent.update(batch)
    next_b, _ = agent.replace(state=restored).update(batch)
    differences = []
    for a, b in zip(jax.tree_util.tree_leaves(next_a.state), jax.tree_util.tree_leaves(next_b.state)):
        a, b = np.asarray(a), np.asarray(b)
        if np.issubdtype(a.dtype, np.inexact):
            if not np.isfinite(a).all() or not np.isfinite(b).all():
                raise AssertionError('Nonfinite continuation state')
            differences.append(float(np.max(np.abs(a-b))))
            np.testing.assert_allclose(a, b, atol=1e-6, rtol=1e-5)
        else:
            np.testing.assert_array_equal(a, b)
    return dict(bitwise_equal=tree_equal(next_a.state, next_b.state),
                max_absolute_difference=max(differences), atol=1e-6, rtol=1e-5)


def make_buffer(env, records, *, corrections=False, seed=42):
    from serl_launcher.data.memory_efficient_replay_buffer import MemoryEfficientReplayBuffer
    from gymnasium import spaces
    count = sum(len(a['actions']) for _, a in records)
    actions = spaces.Box(-1., 1., (6,), np.float32) if env.task_name in ('table72', 'left_cycle') else env.action_space
    buffer = MemoryEfficientReplayBuffer(env.observation_space, actions,
        capacity=2 * count + len(records) + 100, pixel_keys=env.image_keys)
    buffer.seed(seed)
    for entry, arrays in records:
        if entry['identity'] != identity(env.task_name):
            raise ValueError('Replay/environment task identity differs')
        for row in transitions(arrays, only_corrections=corrections):
            if env.task_name in ('table72', 'left_cycle'):
                row = dict(row, actions=row['actions'][:6])
            buffer.insert(row)
    return buffer


def create_bc(config, sample):
    from serl_launcher.utils.launcher import make_bc_agent
    return make_bc_agent(config['seed'], sample, np.zeros(config.get('action_dim', 12), np.float32),
        image_keys=tuple(config['image_keys']), encoder_type='small-cnn',
        proprioception=config['proprioception'], loss='mse', dropout_rate=0.,
        learning_rate=config['learning_rate'], image_augmentation=False)


def make_precision_buffer(env, records):
    """Oversample real executed expert actions near the current phase goal."""
    from gymnasium import spaces
    from serl_launcher.data.memory_efficient_replay_buffer import MemoryEfficientReplayBuffer
    from serl_launcher.utils.proprioception import cycle_goal_features
    rows = []
    for entry, arrays in records:
        if not entry['summary']['success']:
            continue
        for row in transitions(arrays, only_corrections=True):
            feature = cycle_goal_features(row['observations']['state'])[0]
            if np.linalg.norm(feature[70:73]) < .012 and np.linalg.norm(feature[73:]) < .08:
                rows.append(dict(row, actions=row['actions'][:6], dones=True))
    if not rows:
        raise ValueError('No executed successful fine-alignment actions')
    buffer = MemoryEfficientReplayBuffer(env.observation_space, spaces.Box(-1., 1., (6,), np.float32),
        capacity=2*len(rows)+100, pixel_keys=env.image_keys)
    buffer.seed(48)
    for row in rows:
        buffer.insert(row)
    return buffer, len(rows)


def policy_action(agent, observation, env):
    action = np.asarray(agent.sample_actions(observation, argmax=True))
    if env.task_name in ('table72', 'left_cycle'):
        if action.shape != (6,):
            raise ValueError('Table policy must control only the six active dimensions')
        action = np.r_[action, np.zeros(6, np.float32)]
    return action


def load_bc(path, env):
    from serl_launcher.utils.offline_training import restore_snapshot
    metadata = json.loads((path / 'metadata.json').read_text())
    config = metadata['config']
    if config['identity'] != identity(env.task_name):
        raise ValueError('Checkpoint physics/model identity differs')
    sample, _ = env.reset(seed=9999)
    agent = create_bc(config, sample)
    state, _ = restore_snapshot(path, agent.state)
    return agent.replace(state=state), config


def load_policy(path, env):
    from serl_launcher.utils.offline_training import restore_snapshot
    metadata = json.loads((path / 'metadata.json').read_text())
    config = metadata['config']
    if config['identity'] != identity(env.task_name):
        raise ValueError('Checkpoint physics/model identity differs')
    if config['kind'] == 'bc':
        return load_bc(path, env)[0]
    if config['kind'] != 'sac':
        raise ValueError('Unknown checkpoint kind')
    from serl_launcher.utils.bc_sac import make_bc_initialized_sac
    bc, bc_config = load_bc(Path(config['bc_checkpoint']), env)
    sample, _ = env.reset(seed=9999)
    agent = make_bc_initialized_sac(bc, bc_config, sample, actor_lr=3e-6, bc_anchor_weight=100.)
    state, _ = restore_snapshot(path, agent.state)
    return agent.replace(state=state)


def evaluate(args):
    configure_jax()
    env = simulation(args.task)
    agent = load_policy(args.checkpoint, env)
    report = evaluate_agent(agent, env, range(args.seed, args.seed + args.episodes), args.output,
                            spread=args.spread, video_seed=args.seed)
    report.update(checkpoint=str(args.checkpoint.resolve()), checkpoint_sha256=digest(args.checkpoint/'state.msgpack'))
    atomic_json(args.output/'report.json', report)
    env.close()


def teleop(args):
    """Manual simulator collection with the same whole-pair takeover state machine."""
    import cv2
    from luoshi_env.controls import Takeover
    from usb_insertion.mouse import MouseSample, SpaceMouseInput
    if not (os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY')):
        raise RuntimeError('Teleop requires a desktop display; use evaluate for headless rollout')
    args.output.mkdir(parents=True, exist_ok=False)
    env = simulation(args.task, max_steps=1200)
    agent = None
    if args.checkpoint:
        configure_jax()
        agent = load_policy(args.checkpoint, env)
    mouse = SpaceMouseInput(device_path=args.device_path) if args.spacemouse else None
    mapping = env.data.cam('scene').xmat.reshape(3, 3).copy()
    config = dict(initial_arm='left', mouse_count=1, deadzone=.08, hold_button_index=0,
        stop_button_index=1, mapping={s: dict(axes=list(range(6)), signs=[1]*6, gain=[.5]*6,
        base_R_input=mapping.tolist()) for s in ('left', 'right')})
    controls = Takeover(config, collection=agent is None)
    # Camera x/y/z are screen-right/screen-up/toward-viewer, for both arms.
    keys_map = {'d': (0, 1), 'a': (0, -1), 'w': (1, 1), 's': (1, -1),
                'e': (2, 1), 'c': (2, -1), 'i': (3, 1), 'k': (3, -1),
                'j': (4, 1), 'l': (4, -1), 'u': (5, 1), 'o': (5, -1)}
    quitting = False
    events = []
    next_tick = time.monotonic()
    def operator(obs, env, step):
        nonlocal quitting, next_tick
        screen = env.render('overview', 960, 720)
        cv2.putText(screen, f'{controls.mode} / {controls.active_arm} | 1/2 arm, t takeover, p policy, q exit',
                    (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .55, (230, 180, 40), 1)
        cv2.putText(screen, 'WASD/EC translate, IK/JL/UO rotate | screen frame | hold mouse enable to move',
                    (12, 54), cv2.FONT_HERSHEY_SIMPLEX, .5, (230, 180, 40), 1)
        cv2.imshow('AR5 MuJoCo ONLY', cv2.cvtColor(screen, cv2.COLOR_RGB2BGR))
        key_code = cv2.waitKey(1) & 0xff
        key = chr(key_code) if key_code != 255 else ''
        if args.task == 'table72' and key == '2':
            key = ''  # Table task deliberately keeps the right arm parked.
        now = time.monotonic_ns()
        if mouse:
            sample = mouse.poll()
        else:
            axes = np.zeros(6)
            if key in keys_map:
                axis, sign = keys_map[key]
                axes[axis] = sign * .5
            sample = MouseSample(axes, (bool(np.any(axes)), False), now, now)
        proposal = np.zeros(12) if agent is None else policy_action(agent, obs, env)
        action, mode, event = controls.select(proposal, {'left': sample}, [key] if key else [], now)
        events.append(dict(step=step, **event))
        if key == 'q':
            action[:] = 0
            env.max_steps = step + 1
            quitting = True
        next_tick += .05
        time.sleep(max(0., next_tick - time.monotonic()))
        return proposal, 'policy' if mode == 'policy' else 'human', action
    try:
        for episode in range(args.episodes):
            env.max_steps = 1200
            controls = Takeover(config, collection=agent is None)
            events = []
            next_tick = time.monotonic()
            arrays, summary = record_episode(env, args.seed + episode, operator, spread=args.spread)
            summary['manual_stop'] = quitting
            entry = commit_episode(args.output, f'human-{args.seed + episode}', arrays, summary,
                                    'train', corrections=agent is not None)
            atomic_json(args.output / f'events-{episode}.json', events)
            print(json.dumps(entry['summary']), flush=True)
            if quitting or summary['abort_reason']:
                break
    finally:
        if mouse:
            mouse.close()
        env.close()
        cv2.destroyAllWindows()


def evaluate_agent(agent, env, seeds, output, *, spread=1., video_seed=None):
    import imageio.v2 as imageio
    output.mkdir(parents=True, exist_ok=False)
    results = []
    for seed in seeds:
        writer = imageio.get_writer(output / f'rollout-{seed}.mp4', fps=20, codec='libx264', quality=8) if seed == video_seed else None
        try:
            arrays, summary = record_episode(env, seed,
                lambda obs, env, step: (policy_action(agent, obs, env), 'policy'),
                spread=spread, video=writer)
        finally:
            if writer is not None:
                writer.close()
        commit_episode(output, f'eval-{seed}', arrays, summary, 'evaluation')
        results.append(summary)
        print(json.dumps(dict(evaluation=str(output.name), **summary)), flush=True)
    result = dict(identity=identity(env.task_name), episodes=results, successes=sum(r['success'] for r in results),
                  count=len(results), success_rate=float(np.mean([r['success'] for r in results])),
                  interventions=False, seeds=list(seeds), spread=spread)
    atomic_json(output / 'report.json', result)
    return result


def train_bc(args):
    configure_jax()
    import jax
    from serl_launcher.utils.proprioception import fit_luoshi_proprioception
    from serl_launcher.utils.offline_training import (bc_validation, parameter_delta,
        restore_snapshot, save_snapshot, tree_equal)
    args.output.mkdir(parents=True, exist_ok=False)
    env = simulation(args.task)
    train, validation = load_episodes(args.dataset, 'train', args.task), load_episodes(args.dataset, 'validation', args.task)
    assert train and validation and not ({e['summary']['seed'] for e, _ in train} &
                                      {e['summary']['seed'] for e, _ in validation})
    correction_records = []
    correction_buffer = None
    precision_buffer = None
    precision_count = 0
    if args.correction_replay:
        correction_records = [r for path in args.correction_replay
                              for r in load_episodes(path, 'train', args.task) if r[0]['summary']['success']]
        heldout = {e['summary']['seed'] for split in ('validation', 'test')
                   for e, _ in load_episodes(args.dataset, split, args.task)} | set(range(4000, 5000)) | set(range(6000, 8000))
        if not correction_records or heldout & {e['summary']['seed'] for e, _ in correction_records}:
            raise ValueError('Need successful corrections with training-only seeds')
        correction_buffer = make_buffer(env, correction_records, corrections=True, seed=47)
        if not sum(e['summary']['correction_steps'] for e, _ in correction_records):
            raise ValueError('No correction actions available')
    state_parts = [a['obs_state'][:-1] for _, a in train]
    state_parts += [a['obs_state'][:-1][a['sources'] != SOURCES['policy']] for _, a in correction_records]
    states = np.concatenate(state_parts)
    if args.task == 'left_cycle':
        values = states.reshape(-1, 70).astype(np.float64)
        if args.cycle_goal_features:
            from serl_launcher.utils.proprioception import cycle_goal_features
            from luoshi_sim.model import BASES, BASE_ROTATIONS
            np.testing.assert_allclose(BASES['left'], [-.04, 0, 1.3])
            np.testing.assert_allclose(BASE_ROTATIONS['left'], [[0, 0, -1], [0, 1, 0], [1, 0, 0]], atol=1e-12)
            values = cycle_goal_features(values)
        floors = np.full(values.shape[-1], .01)
        for start in (14, 23, 48, 57):
            floors[start:start+3] = .001
        if args.cycle_goal_features:
            floors[70:73] = .001
        scaler = dict(version='luoshi-cycle-goal-79-v1' if args.cycle_goal_features else 'luoshi-cycle-70-v1', mean=values.mean(0).tolist(),
                      scale=np.maximum(values.std(0), floors).tolist(), fitted_frames=len(values))
    else:
        scaler = fit_luoshi_proprioception(states)
    buffer = make_buffer(env, train)
    if args.precision_replay:
        precision_buffer, precision_count = make_precision_buffer(env, train+correction_records)
    val_rows = [row for _, arrays in validation for row in transitions(arrays)]
    if env.task_name in ('table72', 'left_cycle'):
        val_rows = [dict(row, actions=row['actions'][:6]) for row in val_rows]
    sample = next(transitions(train[0][1]))['observations']
    config = dict(kind='bc', identity=identity(env.task_name), seed=42, encoder_type='small-cnn',
        image_keys=list(env.image_keys), action_dim=6 if env.task_name in ('table72', 'left_cycle') else 12,
        executed_action_dim=12, dropout_rate=0., image_augmentation=False,
        proprioception=scaler, learning_rate=args.learning_rate,
        dataset=str(args.dataset.resolve()), dataset_manifest_sha256=digest(args.dataset / 'manifest.json'))
    if args.correction_replay:
        config['correction_commits'] = {str(path.resolve()): digest(path)
            for root in args.correction_replay for path in sorted((root / 'commits').glob('*.json'))}
        config['correction_sampling'] = '50% basic demonstrations / 50% successful executed expert corrections; no policy labels'
    if precision_buffer is not None:
        config['precision_sampling'] = dict(eligible_transitions=precision_count,
            sampling='50% executed expert near-goal actions, 25% demonstrations, 25% corrections (or 50% demonstrations if no corrections)',
            position_radius_m=.012, rotation6_error_norm=.08)
    agent = create_bc(config, sample)
    atomic_json(args.output / 'config.json', config)
    if args.resume:
        state, previous = restore_snapshot(args.resume, agent.state)
        if previous['config'] != config:
            raise ValueError('Resume config differs')
        agent = agent.replace(state=state)
        buffer.np_random.bit_generator.state = previous['data_rng']
        if correction_buffer is not None:
            correction_buffer.np_random.bit_generator.state = previous['correction_rng']
        if precision_buffer is not None:
            precision_buffer.np_random.bit_generator.state = previous['precision_rng']
    if args.steps <= int(agent.state.step):
        raise ValueError('steps must exceed the restored optimizer step')
    metrics = []
    start = time.monotonic()
    initial = bc_validation(agent, val_rows, args.batch_size)
    initial.update(step=int(agent.state.step), seconds=0.)
    metrics.append(initial)
    print(json.dumps(dict(devices=[str(d) for d in jax.devices()], initial=initial)), flush=True)
    best, best_path = np.inf, None
    with (args.output / 'metrics.jsonl').open('w') as stream:
        stream.write(json.dumps(initial) + '\n')
        for _ in range(int(agent.state.step), args.steps):
            regular_size = args.batch_size if precision_buffer is None else args.batch_size//2
            batch = buffer.sample(regular_size if correction_buffer is None else regular_size//2)
            if correction_buffer is not None:
                batch = jax.tree_util.tree_map(lambda a, b: np.concatenate([a, b]), batch,
                                              correction_buffer.sample(regular_size//2))
            if precision_buffer is not None:
                batch = jax.tree_util.tree_map(lambda a, b: np.concatenate([a, b]), batch,
                                              precision_buffer.sample(args.batch_size//2))
            agent, update = agent.update(batch)
            step = int(agent.state.step)
            if step % 100 == 0 or step == args.steps:
                entry = bc_validation(agent, val_rows, args.batch_size)
                entry.update(step=step, train_loss=float(update['actor_loss']), seconds=time.monotonic()-start)
                assert np.isfinite(entry['train_loss'])
                metrics.append(entry)
                stream.write(json.dumps(entry) + '\n'); stream.flush()
                checkpoint = save_snapshot(args.output / 'checkpoints', agent.state,
                    dict(config=config, data_rng=buffer.np_random.bit_generator.state,
                         correction_rng=None if correction_buffer is None else correction_buffer.np_random.bit_generator.state,
                         precision_rng=None if precision_buffer is None else precision_buffer.np_random.bit_generator.state))
                if entry['normalized_action_mse'] < best:
                    best, best_path = entry['normalized_action_mse'], checkpoint
                print(json.dumps(entry), flush=True)
    restored, _ = restore_snapshot(checkpoint, agent.state)
    assert tree_equal(agent.state, restored)
    batch = buffer.sample(args.batch_size)
    updated, _ = agent.update(batch)
    repeated, _ = agent.replace(state=restored).update(batch)
    assert tree_equal(updated.state, repeated.state)
    delta = parameter_delta(agent.state.params, updated.state.params)
    assert delta > 0
    best_state, _ = restore_snapshot(best_path, agent.state)
    best_agent = agent.replace(state=best_state)
    evaluation = evaluate_agent(best_agent, env, range(4000, 4000 + args.eval_episodes), args.output / 'evaluation', video_seed=4000)
    atomic_json(args.output / 'report.json', dict(status='passed', identity=identity(env.task_name), metrics=metrics,
        best_checkpoint=str(best_path.resolve()), final_checkpoint=str(checkpoint.resolve()),
        exact_restore=True, equivalent_next_update=True, next_parameter_delta=delta, evaluation=evaluation))
    env.close()


class Recovery:
    def __init__(self, task='dual_preheld'):
        self.expert = make_expert(task)
        self.active = False
        self.events = []
        self.last_phase = None
        self.best_error = np.inf
        self.last_progress = 0

    def __call__(self, obs, env, step):
        g = env.geometry()
        reason = None
        if not self.active:
            if env.task_name == 'left_cycle':
                error = -env.cycle_potential()
                if env.phase != self.last_phase or error < self.best_error - .002:
                    self.last_phase, self.best_error, self.last_progress = env.phase, error, step
                if step - self.last_progress >= 35:
                    reason = 'phase_progress_stalled_35_steps'
            if g['depth_m'] > -.006 and (g['lateral_m'] > .0007 or g['tilt_rad'] > .035):
                reason = 'misaligned_near_socket'
            elif step >= (240 if env.task_name == 'left_cycle' else 60):
                reason = 'policy_time_budget'
            if reason:
                self.active = True
                self.events.append(dict(step=step, reason=reason, geometry=g,
                                        source='scripted_expert', human_participated=False))
        return (self.expert.action(env), 'scripted_expert') if self.active else None


def collect_corrections(args):
    """Run an actual checkpoint then archive expert takeover, including failures."""
    configure_jax()
    import imageio.v2 as imageio
    args.output.mkdir(parents=True, exist_ok=False)
    env = simulation(args.task)
    agent = load_policy(args.checkpoint, env)
    summaries = []
    for seed in range(args.seed, args.seed+args.episodes):
        recovery = Recovery(args.task)
        writer = imageio.get_writer(args.output / f'takeover-{seed}.mp4', fps=20,
                                   codec='libx264', quality=8) if seed == args.seed else None
        try:
            arrays, summary = record_episode(env, seed,
                lambda obs, env, step: (policy_action(agent, obs, env), 'policy'),
                correction=recovery, spread=args.spread, video=writer)
        finally:
            if writer is not None:
                writer.close()
        summary['takeover_events'] = recovery.events
        commit_episode(args.output, f'online-{seed}', arrays, summary, 'train', corrections=True)
        summaries.append(summary)
        print(json.dumps(summary), flush=True)
    atomic_json(args.output/'report.json', dict(checkpoint=str(args.checkpoint.resolve()),
        checkpoint_sha256=digest(args.checkpoint/'state.msgpack'), episodes=summaries,
        successes=sum(s['success'] for s in summaries), human_participated=False))
    env.close()


def train_hil(args):
    configure_jax()
    import jax
    from flax.core import freeze
    from serl_launcher.utils.bc_sac import make_bc_initialized_sac
    from serl_launcher.utils.offline_training import (parameter_delta, restore_snapshot,
                                                     save_snapshot, tree_equal)
    args.output.mkdir(parents=True, exist_ok=False)
    env = simulation(args.task)
    bc, config = load_bc(args.checkpoint, env)
    sample, _ = env.reset(seed=9999)
    agent = make_bc_initialized_sac(bc, config, sample, actor_lr=3e-6, bc_anchor_weight=100.)
    a, b = np.asarray(bc.sample_actions(sample, argmax=True)), np.asarray(agent.sample_actions(sample, argmax=True))
    transfer_error = float(np.max(np.abs(a-b)))
    assert transfer_error < 1e-6
    if args.initialize_sac:
        initialized, parent = restore_snapshot(args.initialize_sac, agent.state)
        if parent['config']['identity'] != identity(env.task_name) or parent['config']['bc_config'] != config:
            raise ValueError('Online continuation parent model/BC contract differs')
        agent = agent.replace(state=initialized)
    basic_records = load_episodes(args.dataset, 'train', args.task)
    basic = make_buffer(env, basic_records)
    collected, events = [], []
    replay_source = args.replay_source or args.output / 'replay'
    if not args.replay_source:
        for seed in range(args.seed, args.seed + args.episodes):
            recovery = Recovery(args.task)
            arrays, summary = record_episode(env, seed,
                lambda obs, env, step: (policy_action(agent, obs, env), 'policy'),
                correction=recovery, spread=args.collection_spread)
            entry = commit_episode(replay_source, f'online-{seed}', arrays, summary, 'train', corrections=True)
            collected.append((entry, arrays))
            events.append(dict(seed=seed, events=recovery.events))
            print(json.dumps(dict(hil_collection=True, **summary)), flush=True)
        atomic_json(args.output / 'interventions.json', events)
    # Read the committed data, compare the stored correction subset, then train.
    loaded = load_episodes(replay_source, 'train', args.task)
    heldout = {entry['summary']['seed'] for split in ('validation', 'test')
               for entry, _ in load_episodes(args.dataset, split)} | set(range(4000, 5000)) | set(range(6000, 7000))
    if heldout & {entry['summary']['seed'] for entry, _ in loaded}:
        raise ValueError('HIL training seeds overlap a held-out dataset/evaluation')
    online = make_buffer(env, loaded, seed=45)
    correction = make_buffer(env, loaded, corrections=True, seed=46)
    correction_count = sum(e['summary']['correction_steps'] for e, _ in loaded)
    if correction_count == 0:
        raise ValueError('No actual corrections collected; no HIL claim is possible')
    correction_sources = [name for name in ('scripted_expert', 'human')
                          if any(np.any(arrays['sources'] == SOURCES[name]) for _, arrays in loaded)]
    metrics = []
    run_config = dict(kind='sac', identity=identity(env.task_name), bc_config=config,
        bc_checkpoint=str(args.checkpoint.resolve()), dataset_manifest_sha256=digest(args.dataset / 'manifest.json'),
        replay_source=str(replay_source.resolve()),
        replay_commits={p.name: digest(p) for p in sorted((replay_source / 'commits').glob('*.json'))})
    if args.initialize_sac:
        run_config['online_parent'] = dict(checkpoint=str(args.initialize_sac.resolve()),
            sha256=digest(args.initialize_sac / 'state.msgpack'), optimizer_retained=True,
            replay_sampler='new data; seeded afresh')
    if args.resume:
        restored, previous = restore_snapshot(args.resume, agent.state)
        if previous['config'] != run_config:
            raise ValueError('SAC resume config/replay differs')
        agent = agent.replace(state=restored)
        for key, buffer in [('basic', basic), ('online', online), ('correction', correction)]:
            buffer.np_random.bit_generator.state = previous['data_rng'][key]
    original = agent.state.params
    if args.steps <= int(agent.state.step):
        raise ValueError('steps must exceed the parent/restored optimizer step')
    start_update = int(agent.state.step)
    atomic_json(args.output / 'config.json', run_config)
    start = time.monotonic()
    for step in range(int(agent.state.step) + 1, args.steps + 1):
        parts = [basic.sample(args.batch_size//2), online.sample(args.batch_size//4),
                 correction.sample(args.batch_size//4)]
        batch = jax.tree_util.tree_map(lambda *values: np.concatenate(values), *parts)
        anchor = basic.sample(args.batch_size)['observations']
        batch = freeze(dict(batch, bc_observations=anchor,
                            bc_actions=np.asarray(bc.sample_actions(anchor, argmax=True))))
        agent, update = agent.update(batch)
        if step % 50 == 0 or step == args.steps:
            values = scalar_metrics(update)
            assert all(np.isfinite(v) for v in values.values())
            metrics.append(dict(step=step, seconds=time.monotonic()-start, **values))
            with (args.output / 'metrics.jsonl').open('a') as stream:
                stream.write(json.dumps(metrics[-1], allow_nan=False) + '\n')
                stream.flush()
                os.fsync(stream.fileno())
            print(json.dumps(metrics[-1]), flush=True)
        if step % 100 == 0 or step == args.steps:
            checkpoint = save_snapshot(args.output / 'checkpoints', agent.state,
                dict(config=run_config, data_rng={k: v.np_random.bit_generator.state for k, v in
                    [('basic', basic), ('online', online), ('correction', correction)]}))
    restored, _ = restore_snapshot(checkpoint, agent.state)
    assert tree_equal(agent.state, restored)
    continuation = continuation_check(agent, restored, batch)
    delta = parameter_delta(original, agent.state.params)
    actor_delta = parameter_delta(original['modules_actor'], agent.state.params['modules_actor'])
    critic_delta = parameter_delta(original['modules_critic'], agent.state.params['modules_critic'])
    assert delta > 0
    evaluation = evaluate_agent(agent, env, range(4000, 4000 + args.eval_episodes), args.output / 'evaluation', video_seed=4000)
    challenged = evaluate_agent(agent, env, range(6000, 6000 + args.challenge_episodes), args.output / 'challenged', spread=1.25 if args.task == 'left_cycle' else 2., video_seed=6000)
    atomic_json(args.output / 'report.json', dict(status='passed', identity=identity(env.task_name),
        checkpoint=str(checkpoint.resolve()), metrics=metrics, bc_to_sac_action_error=transfer_error,
        start_update=start_update, updates_this_run=int(agent.state.step)-start_update,
        parameter_delta=delta, actor_parameter_delta=actor_delta, critic_parameter_delta=critic_delta,
        exact_restore=True, continuation_check=continuation, config=run_config,
        online_transitions=sum(len(a['actions']) for _, a in loaded), corrections=correction_count,
        human_participated='human' in correction_sources, correction_source='+'.join(correction_sources),
        collection_successes=sum(e['summary']['success'] for e, _ in loaded),
        evaluation=evaluation, challenged=challenged))
    env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('collect')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--episodes', type=int, default=60)
    p.add_argument('--validation-episodes', type=int, default=10)
    p.add_argument('--test-episodes', type=int, default=10)
    p.add_argument('--workers', type=int, default=1, choices=range(1, 9))
    p.add_argument('--resume-collection', action='store_true')
    p.set_defaults(run=collect)
    for name, function in [('evaluate', evaluate), ('teleop', teleop), ('corrections', collect_corrections)]:
        p = sub.add_parser(name)
        p.add_argument('--output', type=Path, required=True)
        p.add_argument('--checkpoint', type=Path, required=name != 'teleop')
        p.add_argument('--seed', type=int, default=7000)
        p.add_argument('--episodes', type=int, default=1)
        p.add_argument('--spread', type=float, default=1.)
        if name == 'teleop':
            p.add_argument('--spacemouse', action='store_true')
            p.add_argument('--device-path')
        p.set_defaults(run=function)
    for name, function in [('bc', train_bc), ('hil', train_hil)]:
        p = sub.add_parser(name)
        p.add_argument('--dataset', type=Path, required=True)
        p.add_argument('--output', type=Path, required=True)
        p.add_argument('--steps', type=int, default=2000 if name == 'bc' else 300)
        p.add_argument('--batch-size', type=int, default=64)
        p.add_argument('--learning-rate', type=float, default=3e-4)
        p.add_argument('--episodes', type=int, default=20)
        p.add_argument('--checkpoint', type=Path)
        p.add_argument('--resume', type=Path)
        p.add_argument('--correction-replay', type=Path, action='append')
        p.add_argument('--cycle-goal-features', action='store_true')
        p.add_argument('--precision-replay', action='store_true')
        p.add_argument('--replay-source', type=Path)
        p.add_argument('--initialize-sac', type=Path)
        p.add_argument('--seed', type=int, default=5000)
        p.add_argument('--collection-spread', type=float, default=2.)
        p.add_argument('--eval-episodes', type=int, default=20)
        p.add_argument('--challenge-episodes', type=int, default=10)
        p.set_defaults(run=function)
    for command_parser in sub.choices.values():
        command_parser.add_argument('--task', choices=('dual_preheld', 'table72', 'left_cycle'), default='dual_preheld')
    args = parser.parse_args()
    if getattr(args, 'batch_size', 64) < 4 or getattr(args, 'batch_size', 64) % 4:
        parser.error('batch-size must be a positive multiple of 4')
    if getattr(args, 'steps', 1) < 1 or not 1 <= args.episodes <= 1000:
        parser.error('steps and episodes must be positive; episodes <= 1000')
    if any(not 1 <= getattr(args, key, 1) <= 1000 for key in
           ('validation_episodes', 'test_episodes', 'eval_episodes', 'challenge_episodes')):
        parser.error('split and evaluation counts must be in [1, 1000]')
    if args.command == 'hil' and not args.checkpoint:
        parser.error('hil requires --checkpoint (BC teacher)')
    if args.command == 'hil' and not 0 <= args.collection_spread <= 3:
        parser.error('collection-spread must be in [0, 3]')
    if args.command == 'bc' and (args.checkpoint or args.replay_source or args.initialize_sac):
        parser.error('BC accepts --resume; SAC/replay initialization options belong to hil')
    if getattr(args, 'precision_replay', False) and (args.command != 'bc' or args.task != 'left_cycle' or not args.cycle_goal_features):
        parser.error('precision-replay requires bc --task left_cycle --cycle-goal-features')
    if getattr(args, 'resume', None) and getattr(args, 'initialize_sac', None):
        parser.error('Choose exact resume or online continuation')
    from fetch_luoshi_assets import verify_assets
    verify_assets()
    args.run(args)


if __name__ == '__main__':
    main()
