"""Explicit episode partitions for repeatable classifier experiments."""


def frozen_classifier_split(entries, manifest):
    """Reject partial, overlapping or stale partitions before loading images."""
    if manifest.get('schema') != 'luoshi-classifier-fixed-split-v1':
        raise ValueError('Unknown classifier fixed split schema')
    groups = manifest.get('groups', {})
    if (not {'train', 'test'} <= set(groups)
            or set(groups) - {'train', 'validation', 'test'}):
        raise ValueError('Fixed split requires train/test and optional validation')
    by_id = {e['episode_id']: e for e in entries}
    if len(by_id) != len(entries):
        raise ValueError('Duplicate annotated episode')
    ids = []
    for group in groups.values():
        if not isinstance(group, list) or not group or not all(isinstance(e, str) for e in group):
            raise ValueError('Each split group must be a nonempty episode list')
        ids.extend(group)
    if len(set(ids)) != len(ids):
        raise ValueError('Overlapping or duplicate split episodes')
    if set(ids) != set(by_id):
        raise ValueError('Fixed split and annotated episodes must match exactly')
    expected = manifest.get('commit_sha256', {})
    if set(expected) != set(by_id) or any(
            expected[eid] != entry['commit_sha256'] for eid, entry in by_id.items()):
        raise ValueError('Fixed split commit hashes differ from annotations')
    result = {name: [by_id[eid] for eid in group] for name, group in groups.items()}
    if not all({r['label'] == 'inserted' for e in group for r in e['ranges']} == {False, True}
               for group in result.values()):
        raise ValueError('Each split group must contain both visual classes')
    return result
