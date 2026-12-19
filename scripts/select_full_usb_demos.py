#!/usr/bin/env python3
"""Select complete expert USB demonstrations without policy or takeover prefixes."""

import argparse
import json
from pathlib import Path
import pickle

from nubelax_sim.episode_data import atomic_write, sha256, write_json


def select_full(source, target):
    doc = json.loads((source / 'manifest.json').read_text())
    if doc['status'] != 'passed':
        raise ValueError('Require a passed source dataset')
    rows = [row for row in doc['episodes'] if row['category'] == 'full_expert']
    if not rows or any(not row['succeed'] for row in rows):
        raise ValueError('Require successful complete expert demonstrations')
    identifiers = {row['episode_id'] for row in rows}
    target.mkdir(parents=True, exist_ok=False)
    exports = {}
    for split, entry in doc['bc_exports'].items():
        path = source / entry['file']
        if sha256(path) != entry['sha256']:
            raise ValueError('Source export hash mismatch')
        with path.open('rb') as stream:
            data = pickle.load(stream)
        selected, offsets = [], []
        for episode in entry['episodes']:
            if episode['episode_id'] not in identifiers:
                continue
            start = len(selected)
            selected.extend(data[episode['start']:episode['stop']])
            offsets.append(dict(episode, start=start, stop=len(selected)))
        if not selected:
            raise ValueError(f'No complete demonstrations in {split}')
        path = target / f'bc_{split}.pkl'
        atomic_write(path, lambda stream: pickle.dump(selected, stream, protocol=pickle.HIGHEST_PROTOCOL))
        exports[split] = dict(file=path.name, sha256=sha256(path), transitions=len(selected), episodes=offsets)
    result = dict(doc, episodes=[dict(row, file=str((source / row['file']).resolve())) for row in rows],
                  bc_exports=exports,
                  source_filter='full_expert only; exclude all scripted takeover/retraction segments',
                  source_manifest=str((source / 'manifest.json').resolve()),
                  source_manifest_sha256=sha256(source / 'manifest.json'))
    result['splits'] = {s: [row['episode_id'] for row in rows if row['split'] == s] for s in exports}
    write_json(target / 'manifest.json', result)
    return exports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    exports = select_full(args.source, args.output)
    print(json.dumps({s: e['transitions'] for s, e in exports.items()}))


if __name__ == '__main__':
    main()
