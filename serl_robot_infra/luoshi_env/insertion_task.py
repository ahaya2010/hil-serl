"""Immutable insertion-only views over complete, committed trajectories.

Indices count transitions: a positive observation at step j is the next
observation of transition j-1. Raw episodes and replay files are never edited.
"""
import json
from pathlib import Path

from .episodes import file_hash
from .visual_reward import validate_ranges

SCHEMA = 'luoshi-insertion-prefix-v1'


def annotated_prefix(annotation, steps):
    validate_ranges(annotation['ranges'], steps)
    starts = [r['start'] for r in annotation['ranges'] if r['label'] == 'inserted']
    if starts:
        stop = min(starts)
        if stop == 0:
            return dict(eligible=False, reason='already_inserted_at_start')
        return dict(eligible=True, stop_exclusive=stop, outcome='success',
                    reward_source='human_insertion_interval')
    if annotation.get('inserted_intervals_complete') and annotation.get('no_insertions'):
        return dict(eligible=True, stop_exclusive=steps, outcome='failure',
                    reward_source='human_confirmed_no_insertion')
    return dict(eligible=False, reason='insertion_labels_incomplete')


def project_prefix(rows, entry):
    """Copy transition metadata, share read-only image arrays, preserve actions."""
    stop = entry['stop_exclusive']
    if (not entry['eligible'] or type(stop) is not int or not 1 <= stop <= len(rows)
            or entry['outcome'] not in ('success', 'failure')):
        raise ValueError('Invalid insertion prefix')
    result = []
    for index, row in enumerate(rows[:stop]):
        last = index == stop - 1
        info = dict(row['infos'], terminated=last, truncated=False,
                    outcome=entry['outcome'] if last else None,
                    task_objective='insertion_only', reward_source=entry['reward_source'])
        result.append(dict(row, rewards=float(last and entry['outcome'] == 'success'),
                           masks=float(not last), dones=last, infos=info))
    return result


def load_manifest(path, buffers, *, require_visual=True, allow_unvalidated=False):
    document = json.loads(Path(path).read_text())
    if document.get('schema') != SCHEMA or document.get('task') != 'insertion_only':
        raise ValueError('Require an insertion-only prefix manifest')
    experimental = document.get('experimental_offline', False)
    if experimental != allow_unvalidated:
        raise ValueError('Experimental manifests require explicit offline-only opt-in')
    if require_visual:
        from .reward_inference import load_acceptance
        approval = document.get('reward_acceptance')
        if not approval or file_hash(approval['path']) != approval['sha256']:
            raise ValueError('Validated visual reward is required before SAC')
        accepted = load_acceptance(approval['path'], allow_unvalidated=allow_unvalidated)
        if document['classifier_sha256'] != accepted['checkpoint_sha256']:
            raise ValueError('Prefix/classifier version mismatch')
        if document['contract_sha256'] != accepted['contract_sha256']:
            raise ValueError('Prefix/classifier contract mismatch')
    for eid, entry in document['episodes'].items():
        if Path(eid).name != eid or file_hash(Path(buffers)/'commits'/(eid+'.json')) != entry['commit_sha256']:
            raise ValueError('Prefix source commit changed: '+eid)
        if require_visual and entry.get('eligible') and entry.get('reward_source') != ('experimental_visual_insertion' if experimental else ('operator_accepted_visual_insertion' if accepted['status'] == 'operator_accepted' else 'validated_visual_insertion')):
            raise ValueError('Cannot mix human/full-cycle reward into visual SAC')
    return document


def filter_split(split, manifest):
    """Keep the original episode split; never promote evaluation data to train."""
    result = dict(split)
    excluded = {}
    for group in ('demo_train', 'demo_validation', 'demo_test', 'online_train', 'online_validation'):
        result[group] = []
        for eid in split[group]:
            entry = manifest['episodes'].get(eid)
            if entry and entry.get('eligible'):
                if entry['commit_sha256'] != split['commit_sha256'][eid]:
                    raise ValueError('Frozen split/prefix commit mismatch: '+eid)
                result[group].append(eid)
            else:
                excluded[eid] = (entry or {}).get('reason', 'not_in_prefix_manifest')
        if group != 'demo_test' and not result[group]:
            raise ValueError('Insertion view has no eligible episodes in '+group)
    result['insertion_exclusions'] = excluded
    return result


def extend_split(previous, candidate):
    """Retain all previous partitions when a later HIL round adds episodes."""
    result = dict(candidate)
    for eid, sha in previous['commit_sha256'].items():
        if candidate['commit_sha256'].get(eid) != sha:
            raise ValueError('Resume audit must retain unchanged previous episodes: '+eid)
    groups = ('demo_train', 'demo_validation', 'demo_test', 'online_train', 'online_validation')
    old_ranges = previous.get('training_ranges', {}).get('episodes', {})
    new_ranges = candidate.get('training_ranges', {}).get('episodes', {})
    for eid in previous['commit_sha256']:
        if old_ranges.get(eid) != new_ranges.get(eid):
            raise ValueError('Cannot change training ranges of previous SAC episodes: '+eid)
    assigned = set().union(*(set(previous[g]) for g in groups))
    for group in groups:
        result[group] = sorted(set(previous[group]) | (set(candidate[group]) - assigned))
    return result
