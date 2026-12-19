"""Atomic paired replay archives. A commit manifest is the visibility boundary.

Only locally generated, trusted pickle files are supported. Incomplete writes
remain diagnostic files and are never restored by globbing the buffer folders.
"""

import copy
import fcntl
import json
import os
from pathlib import Path
import pickle
import uuid

import numpy as np

from usb_insertion.recording import atomic_json, _sync_directory
from .contract import CAMERAS, SCHEMA, STATE_DIM, file_digest


def _id(row):
    info = row['infos']
    if (info.get('schema') != SCHEMA or not isinstance(info.get('episode_id'), str)
            or not info['episode_id'] or type(info.get('step')) is not int or info['step'] < 0):
        raise ValueError('Dual replay rows require schema and unique episode/step IDs')
    return info['episode_id'], info['step']


def _manifests(directory):
    directory = Path(directory)
    values = []
    for path in (directory / 'buffer_commits').glob('*.json'):
        value = json.loads(path.read_text())
        if value.get('schema') != 'luoshi-replay-commit-v1' or type(value.get('end_step')) is not int:
            raise ValueError('Invalid replay commit')
        values.append(value)
    return sorted(values, key=lambda v: v['end_step'])


def committed_snapshot(directory):
    manifests = _manifests(directory)
    return dict(manifests=manifests, end_step=manifests[-1]['end_step'] if manifests else -1,
                online_count=sum(m['buffer']['count'] for m in manifests),
                correction_count=sum(m['demo_buffer']['count'] for m in manifests))


def _same(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return np.array_equal(a, b)
    return a == b


def _validate_pair(batch):
    humans = []
    for row in batch['buffer']:
        _id(row)
        action = np.asarray(row['actions'])
        if action.shape != (12,) or not np.isfinite(action).all() or np.any(np.abs(action) > 1):
            raise ValueError('Invalid archived action')
        for key in ('observations', 'next_observations'):
            obs = row[key]
            if (set(obs) != {'state', *CAMERAS} or np.shape(obs['state']) != (1, STATE_DIM)
                    or not np.isfinite(obs['state']).all()):
                raise ValueError('Invalid archived observation')
            if any(obs[k].shape != (1, 128, 128, 3) or obs[k].dtype != np.uint8 for k in CAMERAS):
                raise ValueError('Invalid archived image')
        if row['masks'] not in (0, 1) or not np.isfinite(row['rewards']):
            raise ValueError('Invalid reward/mask')
        source = row['infos']['action_source']
        if source not in ('human', 'policy'):
            raise ValueError('Unknown replay source')
        if source == 'human':
            humans.append(row)
    if len(humans) != len(batch['demo_buffer']):
        raise ValueError('Paired correction routing mismatch')
    for row, correction in zip(humans, batch['demo_buffer']):
        if not _same(dict(row, dones=True), correction):
            raise ValueError('Correction differs from executed online transition')


def _batches(directory, snapshot=None):
    directory = Path(directory)
    folders = ('buffer', 'demo_buffer')
    seen, previous = set(), -1
    manifests = _manifests(directory) if snapshot is None else snapshot['manifests']
    for manifest in manifests:
        batch = {}
        for folder in folders:
            entry = manifest[folder]
            name = entry['file']
            if Path(name).name != name or not name.endswith('.pkl'):
                raise ValueError('Unsafe replay archive path')
            path = directory / folder / name
            if not path.is_file() or file_digest(path) != entry['sha256']:
                raise ValueError('Committed replay file missing/corrupt')
            with path.open('rb') as stream:
                batch[folder] = pickle.load(stream)
            if len(batch[folder]) != entry['count']:
                raise ValueError('Replay count mismatch')
        if manifest['end_step'] != previous + len(batch['buffer']):
            raise ValueError('Non-contiguous replay commit steps')
        previous = manifest['end_step']
        for row in batch['buffer']:
            key = _id(row)
            if key in seen:
                raise ValueError('Duplicate replay episode/step')
            seen.add(key)
        _validate_pair(batch)
        if manifest.get('ids') != [list(_id(row)) for row in batch['buffer']]:
            raise ValueError('Replay ID index mismatch')
        yield manifest, batch


def iter_committed_pairs(directory, snapshot=None):
    yield from _batches(directory, snapshot=snapshot)


def iter_committed(directory, folder):
    if folder not in ('buffer', 'demo_buffer'):
        raise ValueError('Unknown replay folder')
    for _, batch in _batches(directory):
        yield from batch[folder]


def read_committed(directory, folder):
    if folder not in ('buffer', 'demo_buffer'):
        raise ValueError('Unknown replay folder')
    return list(iter_committed(directory, folder))


def last_committed_step(directory):
    manifests = _manifests(directory)
    return manifests[-1]['end_step'] if manifests else -1


def audit_buffers(directory):
    counts = {'buffer': 0, 'demo_buffer': 0}
    manifests = []
    for manifest, batch in _batches(directory):
        manifests.append(manifest)
        for folder in counts:
            counts[folder] += len(batch[folder])
    last = manifests[-1]['end_step'] if manifests else -1
    directory = Path(directory)
    referenced = {str(Path(folder) / m[folder]['file']) for m in manifests for folder in counts}
    orphaned = [str(p.relative_to(directory)) for folder in counts
                for p in (directory / folder).glob('*.pkl') if str(p.relative_to(directory)) not in referenced]
    return dict(status='passed', commits=len(manifests), last_step=last,
                online_transitions=counts['buffer'], correction_transitions=counts['demo_buffer'],
                ignored_uncommitted_files=sorted(orphaned))


def commit_buffers(directory, pending, interrupted=False):
    if not pending['online']:
        return
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / '.buffer-write.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        manifests = _manifests(directory)
        last = manifests[-1]['end_step'] if manifests else -1
        online, demo = copy.deepcopy(pending['online']), copy.deepcopy(pending['demo'])
        if pending['step'] != last + len(online):
            raise ValueError('Refusing overwrite/gap in replay archive')
        known = {tuple(key) for manifest in manifests for key in manifest['ids']}
        ids = [_id(row) for row in online]
        if len(set(ids)) != len(ids) or known.intersection(ids):
            raise ValueError('Duplicate replay IDs')
        if interrupted:
            online[-1]['dones'] = True
            if demo:
                demo[-1]['dones'] = True
        _validate_pair({'buffer': online, 'demo_buffer': demo})
        humans = [row for row in online if row['infos']['action_source'] == 'human']
        if [_id(row) for row in humans] != [_id(row) for row in demo]:
            raise ValueError('Correction subset differs from online human rows')
        name = f'transitions_{pending["step"]}_{uuid.uuid4().hex}.pkl'
        manifest = dict(schema='luoshi-replay-commit-v1', end_step=pending['step'],
                        interrupted=interrupted, ids=[list(key) for key in ids])
        for folder, rows in (('buffer', online), ('demo_buffer', demo)):
            parent = directory / folder
            parent.mkdir(exist_ok=True)
            _sync_directory(directory)
            path = parent / name
            with path.open('xb') as stream:
                pickle.dump(rows, stream, protocol=pickle.HIGHEST_PROTOCOL)
                stream.flush()
                os.fsync(stream.fileno())
            _sync_directory(parent)
            manifest[folder] = dict(file=name, sha256=file_digest(path), count=len(rows))
        commits = directory / 'buffer_commits'
        commits.mkdir(exist_ok=True)
        _sync_directory(directory)
        atomic_json(commits / f'commit_{pending["step"]:012d}.json', manifest)
        # Only after both archives and the commit marker are durable may callers forget rows.
        pending['online'].clear()
        pending['demo'].clear()
