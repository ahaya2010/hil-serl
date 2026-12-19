"""Versioned simulation episodes and separately committed correction subsets."""

import hashlib
import json
import os
from pathlib import Path
import uuid

import numpy as np

from .env import identity

SOURCES = {'policy': 0, 'scripted_expert': 1, 'human': 2}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{uuid.uuid4().hex}.tmp')
    with tmp.open('w') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)
    fd = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def save_npz(path, arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{uuid.uuid4().hex}.tmp')
    with tmp.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)
    fd = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def record_episode(env, seed, policy, *, correction=None, spread=1., video=None):
    obs, info = env.reset(seed=seed, options={'spread': spread})
    observations, actions, proposed, rewards, masks, dones = [obs], [], [], [], [], []
    sources, terminateds, truncateds, geometry, contacts = [], [], [], [], []
    abort_reason = None
    for step in range(env.max_steps):
        if video is not None:
            frame = np.concatenate([env.render('overview', 640, 480),
                                    env.render('closeup', 640, 480)], axis=1)
            if getattr(env, 'task_name', None) == 'left_cycle':
                import cv2
                status = env.info()
                cv2.putText(frame, f"LEFT USB CYCLE | seed {seed} | {status['phase']} | step {step}",
                            (18, 28), cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 225, 60), 2)
                cv2.putText(frame, f"Inserted {status['inserted']} | Withdrawn {status['withdrawn']} | "
                            f"Home error {1000*status['return_position_error_m']:.1f} mm",
                            (18, 56), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 225, 60), 1)
        try:
            decision = policy(obs, env, step)
            proposal, source = decision[:2]
            action = proposal if len(decision) == 2 else decision[2]
            if correction is not None:
                override = correction(obs, env, step)
                if override is not None:
                    action, source = override
        except (KeyboardInterrupt, RuntimeError) as exc:
            if not actions:
                raise  # No completed transition to commit.
            abort_reason = type(exc).__name__ + ': ' + str(exc)
            dones[-1], terminateds[-1], truncateds[-1], masks[-1] = True, False, True, 1.
            term, trunc = False, True
            info = dict(info, success=False, failure=None)
            break
        if video is not None:
            if getattr(env, 'task_name', None) == 'left_cycle':
                cv2.putText(frame, 'CONTROL: ' + source, (18, 84), cv2.FONT_HERSHEY_SIMPLEX,
                            .6, (255, 150, 50) if source != 'policy' else (80, 255, 120), 2)
            video.append_data(frame)
        nxt, reward, term, trunc, info = env.step(action)
        observations.append(nxt)
        actions.append(info['executed_action'])
        proposed.append(proposal)
        rewards.append(reward)
        masks.append(float(not term))
        dones.append(term or trunc)
        sources.append(SOURCES[source])
        terminateds.append(term)
        truncateds.append(trunc)
        g = info['geometry']
        geometry.append([g['depth_m'], g['lateral_m'], g['tilt_rad']])
        contacts.append(info['peak_contact_force_n'])
        obs = nxt
        if term or trunc:
            break
    arrays = {f'obs_{key}': np.stack([o[key] for o in observations]) for key in obs}
    arrays.update(actions=np.asarray(actions, np.float32), proposed_actions=np.asarray(proposed, np.float32),
        rewards=np.asarray(rewards, np.float32), masks=np.asarray(masks, np.float32),
        dones=np.asarray(dones, bool), sources=np.asarray(sources, np.uint8),
        terminated=np.asarray(terminateds, bool), truncated=np.asarray(truncateds, bool),
        geometry=np.asarray(geometry), contact_force_n=np.asarray(contacts),
        sim_times=np.arange(len(actions) + 1) * .05)
    # A force stop may stop early within its final 50 ms interval.
    arrays['sim_times'][-1] = env.data.time
    summary = dict(seed=seed, task=getattr(env, 'task_name', 'dual_preheld'),
        steps=len(actions), success=info['success'], failure=info['failure'],
        terminated=bool(term), truncated=bool(trunc), final_geometry=info['geometry'],
        correction_steps=int(np.count_nonzero(arrays['sources'] != SOURCES['policy'])),
        source_counts={s: int(np.count_nonzero(arrays['sources'] == i)) for s, i in SOURCES.items()},
        human_participated=bool(np.any(arrays['sources'] == SOURCES['human'])), spread=spread,
        abort_reason=abort_reason)
    if getattr(env, 'task_name', None) == 'left_cycle':
        summary.update({k: info[k] for k in ('phase', 'inserted', 'withdrawn',
            'return_position_error_m', 'return_rotation_error_rad', 'initial_offset_m', 'initial_rotvec_rad', 'reset_rejections')})
        summary['phase_events'] = list(env.events)
    validate_episode(arrays)
    return arrays, summary


def validate_episode(arrays):
    n = len(arrays['actions'])
    if not n or arrays['actions'].shape != (n, 12) or np.any(np.abs(arrays['actions']) > 1):
        raise ValueError('Invalid executed actions')
    for key in ('actions', 'proposed_actions', 'obs_state', 'rewards', 'geometry'):
        if not np.isfinite(arrays[key]).all():
            raise ValueError(f'Nonfinite {key}')
    cycle = arrays['obs_state'].shape[-1] == 70
    if arrays['obs_state'].shape != (n + 1, 1, 70 if cycle else 105):
        raise ValueError('Invalid state sequence')
    if not np.all(np.isin(arrays['sources'], list(SOURCES.values()))):
        raise ValueError('Unknown action source')
    for key in (('left_wrist', 'scene') if cycle else ('left_wrist', 'right_wrist', 'scene')):
        images = arrays['obs_' + key]
        if images.shape != (n + 1, 1, 128, 128, 3) or images.dtype != np.uint8 or images.std() < 5:
            raise ValueError('Missing/invalid rendered RGB')
    np.testing.assert_array_equal(arrays['masks'], 1 - arrays['terminated'])
    np.testing.assert_array_equal(arrays['dones'], arrays['terminated'] | arrays['truncated'])
    if np.any(arrays['terminated'] & arrays['truncated']):
        raise ValueError('An episode cannot both terminate and time out')
    if not arrays['dones'][-1] or np.any(arrays['dones'][:-1]):
        raise ValueError('Invalid episode boundary')
    if np.any(np.diff(arrays['sim_times']) <= 0):
        raise ValueError('Nonmonotonic physics time')


def commit_episode(root, episode_id, arrays, summary, split, *, corrections=False):
    """The JSON commit is written last, after both durable archive files."""
    root = Path(root)
    marker = root / 'commits' / f'{episode_id}.json'
    if marker.exists():
        raise FileExistsError(marker)
    validate_episode(arrays)
    folder = 'buffer' if corrections else 'demonstrations'
    path = root / folder / f'{episode_id}.npz'
    if path.exists():
        raise FileExistsError(path)
    save_npz(path, arrays)
    entry = dict(episode_id=episode_id, split=split, identity=identity(summary.get('task', 'dual_preheld')), summary=summary,
        episode=dict(file=str(path.relative_to(root)), sha256=digest(path)))
    if corrections:
        indices = np.flatnonzero(arrays['sources'] != SOURCES['policy'])
        subset = dict(indices=indices, actions=arrays['actions'][indices],
            rewards=arrays['rewards'][indices], masks=arrays['masks'][indices],
            sources=arrays['sources'][indices], dones=np.ones(len(indices), bool))
        for key in [k for k in arrays if k.startswith('obs_')]:
            subset[key] = arrays[key][indices]
            subset['next_' + key] = arrays[key][indices + 1]
        path = root / 'demo_buffer' / f'{episode_id}.npz'
        save_npz(path, subset)
        entry['corrections'] = dict(file=str(path.relative_to(root)), sha256=digest(path), count=len(indices))
    atomic_json(marker, entry)
    return entry


def load_episodes(root, split=None, task=None):
    root = Path(root)
    records = []
    for marker in sorted((root / 'commits').glob('*.json')):
        entry = json.loads(marker.read_text())
        record_task = entry['identity'].get('task', 'dual_preheld')
        if task is not None and record_task != task:
            raise ValueError('Dataset task differs')
        if entry['identity'] != identity(record_task):
            raise ValueError('Dataset physics/model identity differs')
        if split is not None and entry['split'] != split:
            continue
        path = root / entry['episode']['file']
        if digest(path) != entry['episode']['sha256']:
            raise ValueError('Episode checksum differs')
        with np.load(path, allow_pickle=False) as file:
            arrays = dict(file)
        validate_episode(arrays)
        if 'corrections' in entry:
            path = root / entry['corrections']['file']
            if digest(path) != entry['corrections']['sha256']:
                raise ValueError('Correction checksum differs')
            with np.load(path, allow_pickle=False) as sub:
                indices = np.flatnonzero(arrays['sources'] != SOURCES['policy'])
                np.testing.assert_array_equal(sub['indices'], indices)
                if entry['corrections']['count'] != len(indices):
                    raise ValueError('Correction count differs')
                for key in ('actions', 'rewards', 'masks', 'sources'):
                    np.testing.assert_array_equal(sub[key], arrays[key][indices])
                for key in [k for k in arrays if k.startswith('obs_')]:
                    np.testing.assert_array_equal(sub[key], arrays[key][indices])
                    np.testing.assert_array_equal(sub['next_' + key], arrays[key][indices + 1])
                assert np.all(sub['dones'])
        records.append((entry, arrays))
    return records


def transitions(arrays, *, only_corrections=False):
    keys = [k[4:] for k in arrays if k.startswith('obs_')]
    for i in range(len(arrays['actions'])):
        if only_corrections and arrays['sources'][i] == SOURCES['policy']:
            continue
        yield dict(observations={k: arrays['obs_' + k][i] for k in keys},
            next_observations={k: arrays['obs_' + k][i + 1] for k in keys},
            actions=arrays['actions'][i], rewards=arrays['rewards'][i], masks=arrays['masks'][i],
            dones=True if only_corrections else arrays['dones'][i])
