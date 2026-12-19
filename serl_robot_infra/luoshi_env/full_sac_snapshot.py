"""Extend a frozen training view without changing its evaluation episodes."""
import copy
import json
from pathlib import Path

from .critic_failure_data import load_rows, prepare_rows
from .episodes import digest, file_hash


def training_group(mode, outcome):
    if outcome not in ('success', 'failure'):
        return None
    if mode == 'demo' and outcome == 'success':
        return 'demo_train'
    if mode in ('demo', 'online'):
        return 'failure_train' if outcome == 'failure' else 'online_success_train'
    return None


def extend_training_snapshot(path, buffers, contract, split, groups, terminals):
    document = json.loads(Path(path).read_text())
    if (document['status'] != 'prepared' or document['contract_sha256'] != digest(contract)
            or document['base_split_sha256'] != digest(split)):
        raise ValueError('Full-data snapshot does not match the parent experiment')
    extended = copy.deepcopy(split)
    assigned = {eid for ids in split['groups'].values() for eid in ids}
    protected = set(document['protected_episode_ids'])
    audit = []
    for entry in document['additional_episodes']:
        eid, group = entry['episode'], entry['group']
        if eid in assigned or eid in protected or group not in (
                'demo_train', 'failure_train', 'online_success_train'):
            raise ValueError('Duplicate, held-out or invalid training episode: ' + eid)
        commit, raw = load_rows(buffers, eid, entry['commit_sha256'], contract)
        if training_group(commit['mode'], commit['final']['outcome']) != group:
            raise ValueError('Episode outcome or mode changed: ' + eid)
        rows = prepare_rows(raw, entry['prefix'], entry['training_ranges'],
                            expert=group == 'demo_train')
        if len(rows) != entry['rows']:
            raise ValueError('Full-data view length changed: ' + eid)
        groups.setdefault(group, []).extend(rows)
        terminals.setdefault(group, []).append(rows[-1])
        extended['groups'].setdefault(group, []).append(eid)
        extended['commit_sha256'][eid] = entry['commit_sha256']
        assigned.add(eid)
        audit.append(dict(episode=eid, group=group, rows=len(rows)))
    return extended, dict(path=str(Path(path).resolve()), sha256=file_hash(path),
                          added=audit, summary=document['summary'])
