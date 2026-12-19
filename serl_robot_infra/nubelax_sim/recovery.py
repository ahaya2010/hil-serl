"""Seeded recovery reset distribution and verified training-only replay sources."""

import json
from pathlib import Path
import pickle

import numpy as np

from .episode_data import sha256


def recovery_reset_options(seed):
    category = ('small', 'medium', 'large')[(int(seed) // 2) % 3]
    bounds = {'small': (.002, .004), 'medium': (.008, .012), 'large': (.018, .025)}[category]
    rng = np.random.default_rng(seed)
    angle = rng.uniform(-np.pi, np.pi)
    radius = rng.uniform(*bounds)
    offset = radius * np.array([np.cos(angle), np.sin(angle)])
    return dict(tip_offset=[*offset, 0.],
                orientation_offset=[*rng.uniform(-.035, .035, 2), 0.])


def load_recovery_replay(path):
    """Yield complete training episodes, preserving physical masks and boundaries."""
    path = Path(path)
    manifest = json.loads(path.read_text())
    if manifest['status'] != 'passed' or not manifest.get('synthetic'):
        raise ValueError('Require an audited synthetic recovery dataset')
    train = set(manifest['splits']['train'])
    heldout = set(manifest['splits']['validation']) | set(manifest['splits']['test'])
    if train & heldout:
        raise ValueError('Recovery split overlap')
    seen = set()
    for record in manifest['episodes']:
        if record['split'] != 'train':
            continue
        identifier = record['episode_id']
        if identifier not in train or identifier in seen:
            raise ValueError('Invalid training episode membership')
        seen.add(identifier)
        source = path.parent / record['online_file']
        if sha256(source) != record['online_sha256']:
            raise ValueError('Recovery replay hash mismatch')
        with source.open('rb') as stream:
            rows = pickle.load(stream)
        if len(rows) != record['steps'] or not rows[-1]['dones'] or any(r['dones'] for r in rows[:-1]):
            raise ValueError('Invalid recovery episode boundary')
        yield rows
    if seen != train:
        raise ValueError('Missing training episodes')
