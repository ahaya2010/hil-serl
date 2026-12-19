"""Read-only, episode-disjoint expert/failure views for critic diagnostics."""
import json
from pathlib import Path
import pickle

import numpy as np

from .episodes import digest, file_hash
from .insertion_task import project_prefix
from .training_ranges import apply_ranges, load_ranges


def failure_split(ids, old_split, seed=43):
    """Retain historical holdouts; split only newly encountered failures."""
    ids = set(ids)
    held = ids & set(old_split['online_validation'])
    train = ids & set(old_split['online_train'])
    new = sorted(ids - held - train)
    np.random.default_rng(seed).shuffle(new)
    count = min(len(new) - 1, max(1, round(.2 * len(new)))) if len(new) > 1 else 0
    held.update(new[:count])
    train.update(new[count:])
    if not train or not held or train & held:
        raise ValueError('Need disjoint nonempty failure training and validation')
    return sorted(train), sorted(held)


def discover(buffers, bc, old_split, prefixes):
    buffers = Path(buffers)
    eligible, excluded = {}, {}
    for path in sorted((buffers / 'commits').glob('*.json')):
        commit = json.loads(path.read_text())
        eid = path.stem
        directory = Path(commit['episode_path'])
        report = json.loads((directory.parent / 'report.json').read_text())
        if commit['final']['outcome'] != 'failure':
            continue
        if (commit['episode_id'] != eid or commit['backend'] != 'live'
                or commit['contract_sha256'] != digest(bc['contract'])
                or report['status'] != 'passed' or report['outcome'] != 'failure'):
            excluded[eid] = 'not a passed live failure with matching contract'
            continue
        eligible[eid] = file_hash(path)
    train, held = failure_split(eligible, old_split)
    split = dict(demo_train=old_split['demo_train'],
                 demo_validation=old_split['demo_validation'],
                 demo_test=old_split['demo_test'], failure_train=train,
                 failure_validation=held)
    all_ids = [eid for group in split.values() for eid in group]
    if len(all_ids) != len(set(all_ids)):
        raise ValueError('Diagnostic partitions overlap')
    protected = bc['training_data']['frozen_split']
    if set(split['demo_train'] + train) & set(
            protected['validation_episode_ids'] + protected['test_episode_ids']):
        raise ValueError('BC held-out episode cannot enter training')
    hashes = dict(eligible)
    for group in ('demo_train', 'demo_validation', 'demo_test'):
        for eid in split[group]:
            sha = file_hash(buffers / 'commits' / (eid + '.json'))
            if sha != old_split['commit_sha256'][eid] or sha != prefixes[eid]['commit_sha256']:
                raise ValueError('Expert source changed: ' + eid)
            hashes[eid] = sha
    return dict(groups=split, commit_sha256=hashes, excluded=excluded,
                training_ranges=load_ranges(buffers))


def load_rows(buffers, eid, sha, task):
    marker = Path(buffers) / 'commits' / (eid + '.json')
    if file_hash(marker) != sha:
        raise ValueError('Source commit changed: ' + eid)
    commit = json.loads(marker.read_text())
    directory = Path(commit['episode_path'])
    session = json.loads((directory / 'session.json').read_text())
    report = json.loads((directory.parent / 'report.json').read_text())
    if (session['contract'] != task or session['backend'] != 'live'
            or session.get('purpose', 'task') != 'task' or report['status'] != 'passed'):
        raise ValueError('Ineligible session: ' + eid)
    entry = commit['buffers']['buffer']
    path = Path(buffers) / entry['file']
    if path.parent != Path(buffers) / 'buffer' or file_hash(path) != entry['sha256']:
        raise ValueError('Corrupt replay: ' + eid)
    with path.open('rb') as stream:
        rows = pickle.load(stream)  # Trusted local, hash-checked artifact.
    if len(rows) != entry['count'] or len(rows) != commit['final']['steps']:
        raise ValueError('Wrong episode length')
    for index, row in enumerate(rows):
        if row['infos']['episode_id'] != eid or row['infos']['step'] != index:
            raise ValueError('Noncontiguous replay')
        a = np.asarray(row['actions'])
        if a.shape != tuple(task['action_shape']) or not np.isfinite(a).all() or np.any(abs(a) > 1):
            raise ValueError('Invalid action')
        for key in ('observations', 'next_observations'):
            if not np.isfinite(row[key]['state']).all():
                raise ValueError('Invalid state')
            for camera in task['images']:
                if row[key][camera].shape != (1, 128, 128, 3) or row[key][camera].dtype != np.uint8:
                    raise ValueError('Invalid image')
    return commit, rows


def prepare_rows(rows, prefix, ranges, *, expert=False):
    projected = apply_ranges(project_prefix(rows, prefix), ranges)
    # Preserve a recorded failure stop as terminal supervision even if input
    # recovery was holding then. Do not move done onto an earlier moving action.
    projected = [r for r in projected if not r['infos'].get('input_recovery_hold')
                 or (not expert and r['dones'])]
    if expert and any(r['infos']['action_source'] != 'human' for r in projected):
        raise ValueError('Expert pool must be pure human demonstrations')
    if (not projected or not projected[-1]['dones']
            or sum(bool(r['dones']) for r in projected) != 1
            or sum(float(r['rewards']) for r in projected) != float(prefix['outcome'] == 'success')
            or any(r['masks'] != float(not r['dones']) for r in projected)):
        raise ValueError('Missing or inconsistent terminal after filtering')
    return projected


def load_diagnostic_snapshot(source, buffers, contract):
    """Rebuild an audited diagnostic dataset without rediscovering new episodes."""
    source = Path(source)
    split = json.loads((source / 'split.json').read_text())
    audit = json.loads((source / 'data-audit.json').read_text())
    sample_info = json.loads((source / 'candidate-samples.json').read_text())
    groups = {name: [] for name in split['groups'] if name != 'demo_test'}
    terminals = {name: [] for name in groups}
    lookup = {}
    observed = {name: [] for name in groups}
    partition = [eid for ids in split['groups'].values() for eid in ids]
    if len(partition) != len(set(partition)):
        raise ValueError('Snapshot partitions overlap')
    for entry in audit:
        eid, group = entry['episode'], entry['group']
        if group not in groups or eid not in split['groups'][group]:
            raise ValueError('Audit differs from split')
        _, raw = load_rows(buffers, eid, split['commit_sha256'][eid], contract)
        rows = prepare_rows(raw, entry['prefix'], split['training_ranges'],
                            expert=group.startswith('demo'))
        if len(rows) != entry['rows'] or len(raw) != entry['raw_rows']:
            raise ValueError('Snapshot row count changed: ' + eid)
        groups[group].extend(rows)
        terminals[group].append(rows[-1])
        observed[group].append(eid)
        for row in rows:
            lookup[(eid, row['infos']['step'])] = row
    if any(sorted(observed[g]) != sorted(split['groups'][g]) for g in groups):
        raise ValueError('Missing or duplicate audited episodes')
    selected = []
    for item in sample_info:
        row = lookup[(item['episode'], item['step'])]
        if (item['episode'] not in split['groups'][item['group']]
                or bool(row['dones']) != item['terminal']):
            raise ValueError('Candidate sample changed')
        selected.append(row)
    validation = []
    for eid in split['groups']['demo_validation']:
        rows = [r for r in groups['demo_validation'] if r['infos']['episode_id'] == eid]
        validation.extend(rows[i] for i in np.linspace(
            0, len(rows) - 1, min(32, len(rows)), dtype=int))
    return split, groups, terminals, selected, sample_info, validation
