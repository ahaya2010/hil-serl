#!/usr/bin/env python3
"""Validate visual reward and derive small insertion prefix manifests; no hardware."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for package in ('serl_robot_infra', 'serl_launcher'):
    sys.path.insert(0, str(ROOT/package))
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for command in ('prepare-labels', 'validate-reward', 'derive', 'derive-human'):
        p = sub.add_parser(command)
        p.add_argument('--buffers', type=Path, required=True)
        p.add_argument('--output', type=Path, required=True)
        if command in ('prepare-labels', 'derive-human'):
            p.add_argument('--annotations', type=Path, required=True)
        elif command == 'validate-reward':
            p.add_argument('--classifier-run', type=Path, required=True)
        else:
            p.add_argument('--reward-acceptance', type=Path, required=True)
            p.add_argument('--experimental-offline', action='store_true',help='Derive diagnostic prefixes with an unvalidated classifier; never enables live reward')
    args = parser.parse_args()
    if args.command == 'derive-human':
        from luoshi_env.human_insertion_reward import prepare_human_manifest
        document = prepare_human_manifest(args.annotations, args.buffers, args.output)
        print(json.dumps(dict(episodes=len(document['episodes']),
                              eligible=sum(e['eligible'] for e in document['episodes'].values()),
                              manifest=str(args.output/'prefixes.json'), experimental_offline=True)))
        return
    from luoshi_env.episodes import digest, file_hash, read_buffers
    from luoshi_env.insertion_task import SCHEMA, annotated_prefix
    from luoshi_env.reward_annotations import build_catalog
    from usb_insertion.recording import atomic_json
    import numpy as np
    if args.output.exists():
        raise FileExistsError('Use a new output directory; frozen manifests are not overwritten')
    catalog, excluded = build_catalog(args.buffers)
    if args.command == 'prepare-labels':
        entries = {}
        snapshots = {}
        for path in sorted(args.annotations.glob('*.json')):
            raw = path.read_bytes()
            annotation = json.loads(raw)
            eid = annotation['episode_id']
            if eid not in catalog:
                continue
            entry = catalog[eid]
            if annotation['commit_sha256'] != entry['commit_sha256']:
                raise ValueError('Label commit changed: '+eid)
            marker = json.loads((args.buffers/'commits'/(eid+'.json')).read_text())
            entries[eid] = dict(annotated_prefix(annotation, marker['final']['steps']),
                                commit_sha256=entry['commit_sha256'], raw_steps=marker['final']['steps'],
                                annotation_sha256=hashlib.sha256(raw).hexdigest())
            snapshots[path.name] = raw
        args.output.mkdir(parents=True)
        (args.output/'annotations').mkdir()
        for name, raw in snapshots.items():
            (args.output/'annotations'/name).write_bytes(raw)
        document = dict(schema=SCHEMA, task='insertion_only', status='label_preview_not_for_sac',
                        episodes=entries, excluded=excluded, raw_data_modified=False)
        atomic_json(args.output/'prefixes.json', document)
        print(json.dumps(dict(annotated=len(entries), eligible=sum(e['eligible'] for e in entries.values()),
                              manifest=str(args.output/'prefixes.json')), ensure_ascii=False))
        return

    from luoshi_env.reward_inference import VisualInsertionModel, load_acceptance, sequence_metrics
    from luoshi_env.visual_reward import insertion_reward_trace
    if args.command == 'validate-reward':
        dataset = json.loads((args.classifier_run/'dataset.json').read_text())
        report = json.loads((args.classifier_run/'report.json').read_text())
        if dataset['frame_sampling'] != 'all_frames' or dataset['negative_source'] != 'complement-confirmed':
            raise ValueError('Full interval annotations and their confirmed complement are required')
        model = VisualInsertionModel(report['best_checkpoint'], dataset['contract'])
        groups = dataset['groups']
        sets = [set(v) for v in groups.values()]
        if sum(map(len, sets)) != len(set().union(*sets)):
            raise ValueError('Classifier train/validation/test leakage')
        # A missing independent test set produces diagnostics, never acceptance.
        ids = groups.get('test') or groups['validation']
    else:
        acceptance = load_acceptance(args.reward_acceptance, allow_unvalidated=args.experimental_offline)
        model = VisualInsertionModel(acceptance['checkpoint'])
        frozen_labels = json.loads(Path(acceptance['dataset_path']).read_text())['effective_ranges']
        ids = sorted(catalog)
    args.output.mkdir(parents=True)
    results = {}
    for eid in ids:
        if eid not in catalog:
            raise ValueError('Episode no longer eligible: '+eid)
        marker_path = args.buffers/'commits'/(eid+'.json')
        marker = json.loads(marker_path.read_text())
        commit_sha = file_hash(marker_path)
        if args.command == 'validate-reward' and commit_sha != dataset['commit_sha256'][eid]:
            raise ValueError('Classifier evaluation source changed')
        if marker['contract_sha256'] != digest(model.task):
            raise ValueError('Dataset/classifier contract differs: '+eid)
        rows = read_buffers(args.buffers, episode_ids={eid})['buffer']
        if not rows:
            raise ValueError('Empty committed episode')
        # One causal observation sequence, including the final next observation.
        observations = [rows[0]['observations']] + [r['next_observations'] for r in rows]
        probabilities = []
        for start in range(0, len(observations), 32):
            chunk = observations[start:start+32]
            padded = chunk + [chunk[-1]]*(32-len(chunk))
            probabilities.extend(float(x) for x in model.probabilities(
                {k:np.stack([o[k] for o in padded]) for k in model.keys})[:len(chunk)])
        if args.command == 'validate-reward':
            positive = np.zeros(len(rows), dtype=bool)
            for interval in dataset['effective_ranges'][eid]:
                if interval['label'] == 'inserted':
                    positive[interval['start']:interval['end']] = True
            results[eid] = sequence_metrics(probabilities[:-1], positive)
            # Last next_obs has no independent annotation; do not call it negative.
            atomic_json(args.output/(eid+'-predictions.json'), dict(probabilities=probabilities,
                        annotated_observations=len(rows), commit_sha256=commit_sha))
        else:
            trace = insertion_reward_trace(probabilities[1:])
            entry = dict(eligible=True, stop_exclusive=trace['stop_exclusive'] if trace else len(rows),
                         outcome='success' if trace else 'failure',
                         reward_source='experimental_visual_insertion' if args.experimental_offline else ('operator_accepted_visual_insertion' if acceptance['status'] == 'operator_accepted' else 'validated_visual_insertion'), commit_sha256=commit_sha,
                         raw_steps=len(rows), initial_probability=probabilities[0])
            if probabilities[0] > .85:
                entry.update(eligible=False, reason='already_inserted_or_false_positive_at_start')
            # A missed known success has an unknown insertion boundary; retaining
            # its full trajectory would reintroduce the withdrawal into SAC.
            elif not trace and (marker['mode'] == 'demo' or marker['final']['outcome'] == 'success'
                                or any(r['label']=='inserted' for r in frozen_labels.get(eid, []))):
                entry.update(eligible=False, reason='known_success_without_visual_insertion')
            elif trace and eid in frozen_labels and trace['stop_exclusive'] < len(rows):
                observed = trace['stop_exclusive']
                if not any(r['label']=='inserted' and r['start']<=observed<r['end'] for r in frozen_labels[eid]):
                    if acceptance['status'] == 'operator_accepted':
                        entry['annotation_conflict'] = 'visual_trigger_conflicts_with_human_interval'
                    else:
                        entry.update(eligible=False, reason='visual_trigger_conflicts_with_human_interval')
            if entry['eligible']:
                from usb_insertion.recording import read_steps
                if any(m['command'].get('retreat') and m['command']['sequence'] < entry['stop_exclusive']
                       for _,m in read_steps(Path(marker['episode_path']), array_keys=())):
                    entry.update(eligible=False, reason='preset_reset_inside_task_prefix')
            results[eid] = entry
        print(args.command, eid, results[eid], flush=True)
        atomic_json(args.output/'progress.json', dict(completed=len(results), total=len(ids)))
    if args.command == 'validate-reward':
        positive_episodes = sum(r['positive_episode'] for r in results.values())
        passed = (bool(groups.get('test')) and len(results) >= 2 and positive_episodes >= 2
                  and sum(r['negative_frames'] for r in results.values()) > 0
                  and not any(r['false_positive_frames'] for r in results.values())
                  and all(r['correct_first_trigger'] for r in results.values() if r['positive_episode']))
        checkpoint = Path(model.info['checkpoint'])
        result = dict(schema='luoshi-visual-reward-acceptance-v1', task='insertion_only',
                      status='passed' if passed else 'not_ready', **model.info,
                      metadata_sha256=file_hash(checkpoint/'metadata.json'),
                      dataset_path=str((args.classifier_run/'dataset.json').resolve()),
                      dataset_sha256=file_hash(args.classifier_run/'dataset.json'),
                      independent_test=bool(groups.get('test')), episodes=results,
                      criteria='Independent test >=2 positive episodes, negatives present, zero false-positive frames, all positive episodes trigger inside insertion; p > .85',
                      live_timing_validated=False, hardware_connected=False)
        atomic_json(args.output/'acceptance.json', result)
        print('Reward acceptance:', result['status'], flush=True)
        return 0 if passed else 2
    atomic_json(args.output/'prefixes.json', dict(schema=SCHEMA, task='insertion_only',
                contract_sha256=digest(model.task), classifier_sha256=model.info['checkpoint_sha256'],
                experimental_offline=args.experimental_offline,
                reward_validation_status=acceptance['status'],
                reward_acceptance=dict(path=str(args.reward_acceptance.resolve()), sha256=file_hash(args.reward_acceptance)),
                episodes=results, excluded=excluded, raw_data_modified=False))
    print('Saved insertion-only manifest; original replay and videos unchanged.', flush=True)


if __name__ == '__main__':
    raise SystemExit(main())
