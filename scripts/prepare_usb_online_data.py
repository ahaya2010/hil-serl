#!/usr/bin/env python3
"""Merge only verified A/B training splits; preserve episode and source provenance."""

import argparse
import json
from pathlib import Path
import pickle

from nubelax_sim.episode_data import atomic_write, sha256, write_json
from nubelax_sim.dual_usb import DEFAULT_CONFIG


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-a', type=Path, required=True)
    parser.add_argument('--data-b', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--with-validation', action='store_true', help='Also export the separate A/B validation splits')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    data, offsets, episodes, parents = [], [], [], []
    identifiers = set()
    for port, root in [('A', args.data_a), ('B', args.data_b)]:
        root = root.resolve()
        manifest_path = root/'manifest.json'
        m = json.loads(manifest_path.read_text())
        if (m['status'] != 'passed' or m['target_port'] != port or
                m['config_sha256'] != sha256(DEFAULT_CONFIG)):
            raise ValueError('Wrong station, task or unsuccessful source collection')
        export = m['bc_exports']['train']
        path = root/export['file']
        if sha256(path) != export['sha256']:
            raise ValueError('Source training export changed')
        train_ids = {e['episode_id'] for e in export['episodes']}
        if (train_ids != set(m['splits']['train']) or train_ids & identifiers or
                train_ids & (set(m['splits']['validation']) | set(m['splits']['test']))):
            raise ValueError('Overlapping or incorrectly labeled training episodes')
        identifiers.update(train_ids)
        with path.open('rb') as stream:
            rows = pickle.load(stream)
        if len(rows) != export['transitions']:
            raise ValueError('Transition count differs from manifest')
        shift = len(data)
        for entry in export['episodes']:
            if not rows[entry['stop']-1]['dones']:
                raise ValueError('Missing terminal episode boundary')
            offsets.append(dict(entry, start=entry['start']+shift, stop=entry['stop']+shift, station=port))
        data.extend(rows)
        episodes.extend(dict(e, station=port, source_root=str(root)) for e in m['episodes'])
        parents.append(dict(station=port, path=str(manifest_path), sha256=sha256(manifest_path)))
    output = args.output/'bc_train.pkl'
    atomic_write(output, lambda stream: pickle.dump(data, stream, protocol=pickle.HIGHEST_PROTOCOL))
    manifest = dict(status='passed', format='sim-dataset-v1', source='verified A/B training-split merge',
        schema=m['schema'], task_version=m['task_version'], config_sha256=sha256(DEFAULT_CONFIG),
        target_ports=['A', 'B'], parents=parents, episodes=episodes,
        splits={'train': [e['episode_id'] for e in offsets]},
        bc_exports={'train':dict(file=output.name, sha256=sha256(output), transitions=len(data), episodes=offsets)})
    if args.with_validation:
        validation, val_offsets = [], []
        for parent in parents:
            source = Path(parent['path'])
            m = json.loads(source.read_text())
            export = m['bc_exports']['validation']
            val_ids = {entry['episode_id'] for entry in export['episodes']}
            if (val_ids != set(m['splits']['validation']) or
                    val_ids & set(m['splits']['test'])):
                raise ValueError('Incorrectly labeled validation episodes')
            path = source.parent/export['file']
            if sha256(path) != export['sha256']:
                raise ValueError('Validation export changed')
            with path.open('rb') as stream:
                rows = pickle.load(stream)
            if len(rows) != export['transitions']:
                raise ValueError('Validation transition count mismatch')
            for entry in export['episodes']:
                if entry['episode_id'] in identifiers or not rows[entry['stop']-1]['dones']:
                    raise ValueError('Validation overlaps training or lacks an episode boundary')
                identifiers.add(entry['episode_id'])
                val_offsets.append(dict(entry, start=entry['start']+len(validation),
                                        stop=entry['stop']+len(validation), station=parent['station']))
            validation.extend(rows)
        path = args.output/'bc_validation.pkl'
        atomic_write(path, lambda stream: pickle.dump(validation, stream, protocol=pickle.HIGHEST_PROTOCOL))
        manifest['splits']['validation'] = [e['episode_id'] for e in val_offsets]
        manifest['bc_exports']['validation'] = dict(file=path.name, sha256=sha256(path),
                                                   transitions=len(validation), episodes=val_offsets)
    write_json(args.output/'manifest.json', manifest)
    print(json.dumps(dict(status='passed', transitions=len(data), train_episodes=len(offsets))), flush=True)


if __name__ == '__main__':
    main()
