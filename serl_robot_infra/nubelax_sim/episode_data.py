"""Atomic, non-pickle episode storage and explicit transition reconstruction."""

import hashlib
import json
import os
from pathlib import Path
import pickle
import tempfile

import numpy as np
from scipy.spatial.transform import Rotation

from nubelax.policy_schema import CAMERA_KEYS, SCHEMA_ID

FORMAT_VERSION = 'sim-episode-v1'


def jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    return value


def atomic_write(path, write):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    fd, temporary = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            write(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def write_json(path, value):
    atomic_write(path, lambda f: f.write((json.dumps(jsonable(value), indent=2,
                                                   allow_nan=False) + '\n').encode()))


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


class EpisodeRecorder:
    def __init__(self, observation, info, metadata):
        self.metadata = dict(metadata, format=FORMAT_VERSION, schema=SCHEMA_ID,
                             episode_id=info['episode_id'], seed=info['seed'],
                             randomization=info['randomization'])
        self.observations = [{k: v.copy() for k, v in observation.items()}]
        self.infos = [jsonable(info)]
        self.rows = []

    def append(self, proposed, observation, reward, terminated, truncated, info, phase):
        if self.rows and (self.rows[-1]['terminated'] or self.rows[-1]['truncated']):
            raise ValueError('Cannot append after an episode boundary')
        previous = self.observations[-1]['state'][0]
        current = observation['state'][0]
        # Measured base displacement, distinct from controller-accepted increment.
        rotation_delta = (Rotation.from_euler('xyz', current[3:6]) *
                          Rotation.from_euler('xyz', previous[3:6]).inv()).as_rotvec()
        self.rows.append({
            'policy_actions': np.asarray(proposed, np.float32).copy(),
            'executed_actions': np.asarray(info['executed_action'], np.float32).copy(),
            'intervention_actions': np.asarray(info.get('intervene_action', np.zeros(6)), np.float32),
            'has_intervention': 'intervene_action' in info,
            'actual_tcp_delta': np.r_[current[:3] - previous[:3], rotation_delta],
            'rewards': np.float32(reward), 'terminated': bool(terminated),
            'truncated': bool(truncated), 'action_timestamp_ns': info['action_timestamp_ns'],
            'phases': phase,
        })
        self.observations.append({k: v.copy() for k, v in observation.items()})
        self.infos.append(jsonable(info))

    def finish(self, path):
        if not self.rows or not (self.rows[-1]['terminated'] or self.rows[-1]['truncated']):
            raise ValueError('Only complete episodes can be published')
        arrays = {key: np.asarray([r[key] for r in self.rows]) for key in self.rows[0]}
        for key in ('state', *CAMERA_KEYS):
            arrays['obs_' + key] = np.stack([o[key] for o in self.observations])
        arrays['observation_timestamp_ns'] = np.asarray(
            [i['observation_timestamp_ns'] for i in self.infos], dtype=np.int64)
        arrays['camera_timestamp_ns'] = np.asarray(
            [[i['camera_timestamp_ns'][k] for k in CAMERA_KEYS] for i in self.infos], dtype=np.int64)
        arrays['metadata_json'] = np.asarray(json.dumps(jsonable(self.metadata), allow_nan=False))
        arrays['infos_json'] = np.asarray(json.dumps(self.infos, allow_nan=False))
        validate_episode(arrays)
        atomic_write(path, lambda f: np.savez_compressed(f, **arrays))
        return arrays


def load_episode(path):
    with np.load(path, allow_pickle=False) as data:
        arrays = {k: data[k] for k in data.files}
    validate_episode(arrays)
    return arrays


def validate_episode(a):
    metadata = json.loads(str(a['metadata_json']))
    infos = json.loads(str(a['infos_json']))
    n = len(a['rewards'])
    if metadata['format'] != FORMAT_VERSION or metadata['schema'] != SCHEMA_ID or n == 0:
        raise ValueError('Invalid episode format')
    if len(infos) != n + 1:
        raise ValueError('Observation metadata must include reset and terminal frame')
    for key, shape, dtype in [('state', (n + 1, 1, 19), np.float32),
                              *[(k, (n + 1, 1, 128, 128, 3), np.uint8) for k in CAMERA_KEYS]]:
        value = a['obs_' + key]
        if value.shape != shape or value.dtype != dtype or not np.isfinite(value).all():
            raise ValueError(f'Invalid observation: {key}')
    for key in ('policy_actions', 'executed_actions', 'intervention_actions', 'actual_tcp_delta'):
        if a[key].shape != (n, 6) or not np.isfinite(a[key]).all():
            raise ValueError(f'Invalid action/displacement: {key}')
    if np.any(np.abs(a['executed_actions']) > 1):
        raise ValueError('Executed action out of bounds')
    for key in ('rewards', 'terminated', 'truncated', 'has_intervention', 'phases', 'action_timestamp_ns'):
        if a[key].shape != (n,):
            raise ValueError(f'Invalid transition length: {key}')
    for key in ('terminated', 'truncated', 'has_intervention'):
        if a[key].dtype != np.bool_:
            raise ValueError(f'Expected boolean flags: {key}')
    if not np.isfinite(a['rewards']).all() or np.any(a['terminated'] & a['truncated']):
        raise ValueError('Invalid reward or simultaneous terminal/truncated flags')
    done = a['terminated'] | a['truncated']
    if done.shape != (n,) or not done[-1] or done[:-1].any():
        raise ValueError('Episode has a missing or interior boundary')
    timestamps = a['observation_timestamp_ns']
    if (timestamps.shape != (n + 1,) or np.any(np.diff(timestamps) < 0) or
            not np.array_equal(a['action_timestamp_ns'], timestamps[:-1]) or
            a['camera_timestamp_ns'].shape != (n + 1, 2) or
            not np.array_equal(a['camera_timestamp_ns'], np.repeat(timestamps[:, None], 2, axis=1))):
        raise ValueError('Action, state and camera timestamps are misaligned')
    for index in np.flatnonzero(np.diff(timestamps) == 0):
        info = infos[index + 1]
        if not (a['terminated'][index] and info.get('command_accepted') is False and info['substeps'] == 0):
            raise ValueError('Zero-duration transitions require explicit controller rejection')
    if np.any(a['rewards'][:-1] != 0) or a['rewards'][-1] != float(infos[-1]['succeed']):
        raise ValueError('Reward/terminal label mismatch')
    for i, info in enumerate(infos):
        if info['episode_id'] != metadata['episode_id'] or info['seed'] != metadata['seed']:
            raise ValueError('Mixed episodes')
        if info['observation_timestamp_ns'] != timestamps[i]:
            raise ValueError('Metadata timestamp mismatch')
        if i:
            if (info['dones'] != bool(done[i-1]) or
                    info['masks'] != float(1 - a['terminated'][i-1]) or
                    not np.array_equal(info['executed_action'], a['executed_actions'][i-1])):
                raise ValueError('Transition metadata mismatch')
            override = 'intervene_action' in info
            if override != bool(a['has_intervention'][i-1]):
                raise ValueError('Missing intervention flag')
            if override and not np.array_equal(a['intervention_actions'][i-1], a['executed_actions'][i-1]):
                raise ValueError('Intervention differs from executed command')
    expected_delta = np.diff(a['obs_state'][:, 0, :3], axis=0)
    if not np.allclose(expected_delta, a['actual_tcp_delta'][:, :3], atol=1e-9, rtol=0):
        raise ValueError('Measured displacement mismatch')
    rotations = Rotation.from_euler('xyz', a['obs_state'][:, 0, 3:6])
    expected_rotation = (rotations[1:] * rotations[:-1].inv()).as_rotvec()
    if not np.allclose(expected_rotation, a['actual_tcp_delta'][:, 3:], atol=1e-9, rtol=0):
        raise ValueError('Measured angular displacement mismatch')
    return metadata, infos


def transitions(a):
    """Standard replay dicts; both image arrays retain their one-frame stack."""
    for i in range(len(a['rewards'])):
        yield {
            'observations': {k: a['obs_' + k][i].copy() for k in ('state', *CAMERA_KEYS)},
            'next_observations': {k: a['obs_' + k][i + 1].copy() for k in ('state', *CAMERA_KEYS)},
            'actions': a['executed_actions'][i].copy(),
            'rewards': a['rewards'][i], 'masks': np.float32(1 - a['terminated'][i]),
            'dones': bool(a['terminated'][i] or a['truncated'][i]),
        }


def stratified_split(records, ratios, seed):
    if len(ratios) != 3 or min(ratios) <= 0 or not np.isclose(sum(ratios), 1):
        raise ValueError('Three positive split ratios summing to one are required')
    rng = np.random.default_rng(seed)
    split = {key: [] for key in ('train', 'validation', 'test')}
    for category in sorted({r['stratum'] for r in records}):
        group = [r['episode_id'] for r in records if r['stratum'] == category]
        rng.shuffle(group)
        counts = np.floor(np.asarray(ratios) * len(group)).astype(int)
        for index in np.argsort(-(np.asarray(ratios) * len(group) - counts), kind='stable')[:len(group)-sum(counts)]:
            counts[index] += 1
        offset = 0
        for name, count in zip(split, counts):
            split[name].extend(group[offset:offset + count])
            offset += count
    return split


def export_successes(root, records, split):
    """One ordinary pickle list per split, linked to ordered episode offsets."""
    root = Path(root)
    by_id = {r['episode_id']: r for r in records}
    exports = {}
    for name, identifiers in split.items():
        data, offsets = [], []
        for identifier in identifiers:
            record = by_id[identifier]
            if not record['succeed']:
                continue
            start = len(data)
            data.extend(transitions(load_episode(root / record['file'])))
            offsets.append({'episode_id': identifier, 'start': start, 'stop': len(data)})
        path = root / f'bc_{name}.pkl'
        atomic_write(path, lambda stream: pickle.dump(data, stream, protocol=pickle.HIGHEST_PROTOCOL))
        exports[name] = {'file': path.name, 'sha256': sha256(path),
                         'transitions': len(data), 'episodes': offsets}
        del data
    return exports
