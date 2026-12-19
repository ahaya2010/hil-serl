#!/usr/bin/env python3
"""Audit completed v5 episodes for a frozen full-data comparison; no hardware."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from luoshi_env.critic_failure_data import load_rows, prepare_rows
from luoshi_env.episodes import digest, file_hash
from luoshi_env.full_sac_snapshot import training_group
from luoshi_env.reward_inference import load_acceptance, VisualInsertionModel
from luoshi_env.training_ranges import load_ranges
from luoshi_env.visual_reward import insertion_reward_trace
from usb_insertion.recording import atomic_json, read_steps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--buffers', type=Path, required=True)
    parser.add_argument('--profile', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    split = json.loads((args.source/'split.json').read_text())
    base_config = json.loads((args.source/'config.json').read_text())
    base_audit = json.loads((args.source/'data-audit.json').read_text())
    meta = json.loads((args.source/'checkpoints/step_00020000/metadata.json').read_text())
    task = meta['contract']
    profile = json.loads(args.profile.read_text())
    approval = load_acceptance(profile['reward_acceptance'], task)
    production = Path(profile['output'])
    upstream = Path(base_config['source'])/'training/checkpoints/step_00000000/metadata.json'
    upstream_split = json.loads(upstream.read_text())['training_data']
    protected = {eid for key, ids in split['groups'].items()
                 if key.endswith(('validation', 'test')) for eid in ids}
    protected.update(upstream_split['online_validation'])
    assigned = {eid for ids in split['groups'].values() for eid in ids}
    range_path = args.buffers/'training-intervals.json'
    if not range_path.exists():
        range_path = args.buffers/'training-ranges.json'
    ranges = json.loads(range_path.read_text()) if range_path.exists() else {}
    additions, excluded, inventory = [], {}, Counter()
    model = None
    # Freeze the inventory now, not after the preceding long run finishes.
    markers = sorted((args.buffers/'commits').glob('*.json'))
    frozen_hashes = {p.stem: file_hash(p) for p in markers}
    for index, marker in enumerate(markers):
        eid = marker.stem
        commit = json.loads(marker.read_text())
        mode, outcome = commit['mode'], commit['final']['outcome']
        inventory[f'{mode}/{outcome}'] += 1
        if eid in assigned:
            if frozen_hashes[eid] != split['commit_sha256'][eid]:
                raise ValueError('Parent source changed: ' + eid)
            continue
        if eid in protected:
            excluded[eid] = 'protected historical validation/test'
            continue
        group = training_group(mode, outcome)
        if group is None:
            excluded[eid] = 'not completed success/failure'
            continue
        try:
            _, raw = load_rows(args.buffers, eid, frozen_hashes[eid], task)
            if outcome == 'failure':
                prefix = dict(eligible=True, outcome='failure', stop_exclusive=len(raw),
                              reward_source='operator_confirmed_failure_diagnostic')
                selected_ranges = {}
            else:
                cached = None
                for directory in ('training/visual-relabels', 'inputs/visual-relabels'):
                    path = production/directory/(eid+'.json')
                    if not path.exists():
                        continue
                    candidate = json.loads(path.read_text())
                    if (candidate.get('commit_sha256') == frozen_hashes[eid]
                            and candidate.get('classifier_sha256') == approval['checkpoint_sha256']):
                        cached = candidate
                        break
                if cached is None:
                    if model is None:
                        model = VisualInsertionModel(approval['checkpoint'], task)
                    observations = [raw[0]['observations']] + [r['next_observations'] for r in raw]
                    probabilities = []
                    for start in range(0, len(observations), 32):
                        chunk = observations[start:start+32]
                        padded = chunk + [chunk[-1]]*(32-len(chunk))
                        probabilities.extend(float(x) for x in model.probabilities(
                            {key:np.stack([o[key] for o in padded]) for key in model.keys})[:len(chunk)])
                else:
                    probabilities = cached['probabilities']
                if len(probabilities) != len(raw)+1:
                    raise ValueError('Visual trace length differs')
                if probabilities[0] > .85:
                    raise ValueError('Initial observation already classified inserted')
                trace = insertion_reward_trace(probabilities[1:])
                if trace is None:
                    raise ValueError('Recorded success without visual insertion')
                prefix = dict(eligible=True, outcome='success',
                    stop_exclusive=trace['stop_exclusive'], reward_source='operator_accepted_visual_insertion')
                # Failure labels can invalidate older success trims. Only
                # validate/apply the trim for this successful episode.
                selected_ranges = load_ranges(args.buffers, ranges, episode_ids={eid})
                atomic_json(args.output/(eid+'-visual.json'), dict(probabilities=probabilities,
                    classifier_sha256=approval['checkpoint_sha256'], used_existing_trace=cached is not None))
            for _, metadata in read_steps(Path(commit['episode_path']), array_keys=()):
                if metadata['command'].get('retreat') and metadata['command']['sequence'] < prefix['stop_exclusive']:
                    raise ValueError('Reset command inside task prefix')
            rows = prepare_rows(raw, prefix, selected_ranges, expert=group == 'demo_train')
            additions.append(dict(episode=eid, group=group, commit_sha256=frozen_hashes[eid],
                prefix=prefix, training_ranges=selected_ranges, rows=len(rows), raw_rows=len(raw),
                outcome=outcome, mode=mode))
        except (ValueError, OSError, KeyError) as exc:
            excluded[eid] = str(exc)
        if index % 20 == 0:
            print('AUDIT', index+1, '/', len(markers), 'added', len(additions), flush=True)
    for eid, sha in frozen_hashes.items():
        if file_hash(args.buffers/'commits'/(eid+'.json')) != sha:
            raise ValueError('Commit changed during audit: '+eid)
    base_training = [e for e in base_audit if e['group'].endswith('_train')]
    counts = Counter(e['group'] for e in base_training)
    counts.update(e['group'] for e in additions)
    frames = Counter()
    for entry in base_training + additions:
        frames[entry['group']] += entry['rows']
    summary = dict(committed_episodes=len(markers), inventory=dict(inventory),
        training_episodes=sum(counts.values()), training_episodes_by_group=dict(counts),
        training_frames_by_group=dict(frames), additional_episodes=len(additions),
        excluded_additional=len(excluded), protected_episodes=len(protected))
    atomic_json(args.output/'snapshot.json', dict(status='prepared', base_source=str(args.source.resolve()),
        base_split_sha256=digest(split), contract_sha256=digest(task),
        classifier_sha256=approval['checkpoint_sha256'], protected_episode_ids=sorted(protected),
        commit_inventory_sha256=frozen_hashes, additional_episodes=additions,
        exclusions=excluded, summary=summary))
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
