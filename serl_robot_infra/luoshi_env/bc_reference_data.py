"""Frozen, human-reviewed successful interventions for auxiliary actor BC."""
import json
from pathlib import Path

from .critic_failure_data import load_rows, prepare_rows
from .episodes import digest, file_hash
from .human_insertion_reward import load_human_manifest


def load_reviewed_interventions(metadata, manifest, buffers, task, protected):
    """Reuse an existing training split; never infer review from success alone."""
    metadata, manifest, buffers = map(Path, (metadata, manifest, buffers))
    meta = json.loads(metadata.read_text())
    labels = load_human_manifest(manifest, buffers)
    if meta['contract'] != task or labels['contract_sha256'] != digest(task):
        raise ValueError('BC reference input contract differs')
    split = meta['training_data']
    protected = set(protected) | set(split['online_validation']) | set(
        split['demo_validation']) | set(split['demo_test'])
    rows, audit, excluded = [], [], {}
    for eid in split['online_train']:
        prefix = labels['episodes'].get(eid)
        if eid in protected or not prefix or prefix['outcome'] != 'success':
            excluded[eid] = 'holdout or no reviewed successful insertion'
            continue
        sha = split['commit_sha256'][eid]
        if sha != prefix['commit_sha256']:
            raise ValueError('BC reference split/annotation mismatch: ' + eid)
        commit, raw = load_rows(buffers, eid, sha, task)
        if commit['final']['outcome'] != 'success':
            excluded[eid] = 'episode is not success'
            continue
        projected = prepare_rows(raw, prefix, {})
        human = [r for r in projected if r['infos']['action_source'] == 'human'
                 and r['infos']['takeover_id'] > 0 and not r['infos'].get('input_recovery_hold')]
        rows.extend(human)
        audit.append(dict(episode=eid, steps=len(human), commit_sha256=sha,
                          prefix=prefix, selected_steps=[r['infos']['step'] for r in human]))
    if not rows:
        raise ValueError('No reviewed training interventions for BC')
    return rows, dict(metadata=str(metadata.resolve()), metadata_sha256=file_hash(metadata),
                     manifest=str(manifest.resolve()), manifest_sha256=file_hash(manifest),
                     episodes=audit, excluded=excluded, steps=len(rows),
                     selection='human takeover_id>0 within human-reviewed success prefix; training split only')
