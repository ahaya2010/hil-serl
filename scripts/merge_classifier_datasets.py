#!/usr/bin/env python3
"""Compose explicit episode splits without copying images or changing labels."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    from nubelax_sim.episode_data import sha256, write_json
    spec = json.loads(args.spec.read_text())
    entries = {key: [] for key in ('train', 'validation', 'test')}
    records, sources = [], []
    identifiers, seeds = set(), set()
    common = None
    for source in spec['sources']:
        root = Path(source['root']).resolve()
        dataset = json.loads((root/'manifest.json').read_text())
        classifier = json.loads((root/'classifier_manifest.json').read_text())
        if dataset['status'] != 'passed':
            raise ValueError('Source dataset is incomplete')
        task = {k: dataset[k] for k in ('schema', 'task_version', 'config_sha256', 'model_source_sha256')}
        if common is not None and common != task:
            raise ValueError('Source datasets implement different tasks')
        common = task
        by_id = {r['episode_id']: r for r in dataset['episodes']}
        for original, destination in source['splits'].items():
            for entry in classifier['splits'][original]:
                record = by_id[entry['episode_id']]
                if record['episode_id'] in identifiers or record['seed'] in seeds:
                    raise ValueError('Repeated episode or reset seed in composed splits')
                identifiers.add(record['episode_id']); seeds.add(record['seed'])
                path = root/entry['file']
                if sha256(path) != record['sha256']:
                    raise ValueError('Source episode hash mismatch')
                entries[destination].append(dict(entry, file=str(path)))
                records.append(dict(record, file=str(path), provider=dataset.get('source', 'unspecified')))
        sources.append(dict(source, root=str(root), manifest_sha256=sha256(root/'manifest.json'),
                            classifier_manifest_sha256=sha256(root/'classifier_manifest.json')))
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output/'classifier_manifest.json', {'splits': entries,
               'label_semantics': 'same-observation original full task succeed; no relabelling'})
    write_json(args.output/'manifest.json', dict(common, status='passed', episodes=records,
               sources=sources, format='sim-classifier-merge-v1', spec_sha256=sha256(args.spec)))
    write_json(args.output/'seed_manifest.json', {'gate': [], 'collection_attempts': sorted(seeds),
               'reserved_final_evaluation': []})
    print({k: len(v) for k, v in entries.items()})


if __name__ == '__main__':
    main()
