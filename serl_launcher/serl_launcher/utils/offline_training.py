"""Explicit offline data and complete, atomic training snapshots."""

import hashlib
import json
import os
from pathlib import Path
import pickle
import shutil
import tempfile
from collections.abc import Mapping

import jax
import numpy as np
from flax import serialization
from flax.core import freeze


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def json_value(value):
    if isinstance(value, Mapping):
        return {k: json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(v) for v in value]
    if isinstance(value, (np.ndarray, np.generic, jax.Array)) or hasattr(value, '__jax_array__'):
        return np.asarray(value).tolist()
    return value


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(json_value(value), indent=2, allow_nan=False) + '\n')
    os.replace(temporary, path)


def save_snapshot(root, state, metadata):
    """Serialize params, optimizer, step and model RNG; data RNG is in metadata."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    destination = root / f'step_{int(state.step):08d}'
    if destination.exists():
        raise FileExistsError(destination)
    temporary = Path(tempfile.mkdtemp(prefix='.snapshot-', dir=root))
    try:
        payload = serialization.to_bytes(jax.device_get(state))
        with open(temporary / 'state.msgpack', 'wb') as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        write_json(temporary / 'metadata.json', dict(metadata, step=int(state.step),
                   format='serl-offline-state-v1', state_sha256=hashlib.sha256(payload).hexdigest()))
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return destination


def restore_snapshot(path, template):
    path = Path(path)
    metadata = json.loads((path / 'metadata.json').read_text())
    if metadata['format'] != 'serl-offline-state-v1' or sha256(path / 'state.msgpack') != metadata['state_sha256']:
        raise ValueError('Checkpoint format/hash mismatch')
    state = serialization.from_bytes(template, (path / 'state.msgpack').read_bytes())
    if int(state.step) != metadata['step']:
        raise ValueError('Checkpoint step mismatch')
    return jax.device_put(state), metadata


def tree_equal(first, second):
    return all(np.array_equal(np.asarray(a), np.asarray(b)) for a, b in zip(
        jax.tree_util.tree_leaves(first), jax.tree_util.tree_leaves(second)))


def initialize_parameters(path, template):
    """Copy checkpoint parameters while retaining a fresh optimizer, step and RNG."""
    if int(template.step) != 0:
        raise ValueError('Parameter initialization requires a fresh training state')
    restored, metadata = restore_snapshot(path, template)
    if jax.tree_util.tree_structure(restored.params) != jax.tree_util.tree_structure(template.params):
        raise ValueError('Initialization parameter structure differs')
    for source, target in zip(jax.tree_util.tree_leaves(restored.params),
                              jax.tree_util.tree_leaves(template.params)):
        if source.shape != target.shape or source.dtype != target.dtype:
            raise ValueError('Initialization parameter shape/dtype differs')
    return template.replace(params=restored.params), metadata


def parameter_delta(first, second):
    return max(float(np.max(np.abs(np.asarray(a) - np.asarray(b)))) for a, b in zip(
        jax.tree_util.tree_leaves(first), jax.tree_util.tree_leaves(second)))


def load_demonstrations(path, expected_split=None):
    """No globbing, no zero-action filtering. Check P3 export provenance when present."""
    path = Path(path).resolve()
    provenance = {'path': str(path), 'sha256': sha256(path)}
    manifest_path = path.parent / 'manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        matches = [(name, entry) for name, entry in manifest.get('bc_exports', {}).items()
                   if entry['file'] == path.name]
        if len(matches) != 1:
            raise ValueError('Explicit demonstration file is not listed in its dataset manifest')
        split, entry = matches[0]
        if manifest['status'] != 'passed' or entry['sha256'] != provenance['sha256']:
            raise ValueError('Dataset status/hash mismatch')
        if expected_split and split != expected_split:
            raise ValueError(f'Expected {expected_split}, got {split}')
        provenance.update(split=split, episodes=[e['episode_id'] for e in entry['episodes']],
                          dataset_manifest_sha256=sha256(manifest_path),
                          task_version=manifest['task_version'], schema=manifest['schema'])
    with open(path, 'rb') as stream:
        data = pickle.load(stream)  # Explicit local user-provided dataset only.
    filtered = []
    for item in data:
        if item.get('valid', True):
            filtered.append(item)
        elif filtered and not filtered[-1].get('dones', False):
            # A removed transition breaks pixel continuity in memory-efficient replay.
            # Cut the stored sequence while retaining the physical bootstrap mask.
            filtered[-1] = dict(filtered[-1], dones=True)
    data = filtered
    if not data:
        raise ValueError('No valid demonstration transitions')
    for item in data:
        if not np.isfinite(item['actions']).all():
            raise ValueError('Nonfinite demonstration action')
    provenance['transitions'] = len(data)
    provenance['zero_actions'] = sum(not np.any(t['actions']) for t in data)
    return data, provenance


def check_disjoint(train, validation):
    if train['sha256'] == validation['sha256'] or train['path'] == validation['path']:
        raise ValueError('Training and validation data overlap')
    if set(train.get('episodes', ())) & set(validation.get('episodes', ())):
        raise ValueError('Training and validation episode IDs overlap')


def collate(records):
    return freeze({
        'observations': {key: np.stack([t['observations'][key] for t in records])
                         for key in records[0]['observations']},
        'actions': np.stack([t['actions'] for t in records]),
    })


def bc_validation(agent, records, batch_size):
    if not records or batch_size < 1:
        raise ValueError('Validation requires records and a positive batch size')
    action_shape = np.asarray(records[0]['actions']).shape
    if len(action_shape) != 1 or action_shape[0] < 1:
        raise ValueError('Expected a nonempty action vector')
    action_dim = action_shape[0]
    if any(np.asarray(row['actions']).shape != action_shape for row in records):
        raise ValueError('Inconsistent validation action shapes')
    squared, absolute, count = np.zeros(action_dim), np.zeros(action_dim), 0
    for start in range(0, len(records), batch_size):
        batch = collate(records[start:start + batch_size])
        predictions = np.asarray(agent.sample_actions(batch['observations'], argmax=True))
        if predictions.shape != batch['actions'].shape:
            raise ValueError('Prediction/action shape mismatch')
        difference = predictions - np.asarray(batch['actions'])
        if not np.isfinite(difference).all():
            raise FloatingPointError('Nonfinite validation prediction')
        squared += (difference ** 2).sum(axis=0)
        absolute += np.abs(difference).sum(axis=0)
        count += len(difference)
    return {'normalized_action_mse': float(squared.sum() / (count * action_dim)),
            'normalized_action_mae': float(absolute.sum() / (count * action_dim)),
            'per_axis_rmse': np.sqrt(squared / count).tolist(), 'transitions': count}
