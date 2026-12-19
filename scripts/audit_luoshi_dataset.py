#!/usr/bin/env python3
"""Stream-validate committed AR5 episodes before reuse or training."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'serl_robot_infra'))
import numpy as np
from luoshi_sim.data import SOURCES, atomic_json, digest, validate_episode
from luoshi_sim.env import identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    root = args.dataset.resolve()
    manifest = json.loads((root / 'manifest.json').read_text())
    assert manifest['status'] == 'passed'
    expected = identity(manifest['identity']['task'])
    assert manifest['identity'] == expected
    counts, steps, sources, seeds = Counter(), Counter(), Counter(), {}
    ids = set()
    for entry in manifest['episodes']:
        episode_id, split = entry['episode_id'], entry['split']
        assert episode_id not in ids
        ids.add(episode_id)
        assert json.loads((root / 'commits' / f'{episode_id}.json').read_text()) == entry
        assert entry['identity'] == expected
        seed = entry['summary']['seed']
        assert seed not in seeds, f'Duplicate seed {seed}: {seeds.get(seed)} / {split}'
        seeds[seed] = split
        path = root / entry['episode']['file']
        assert path.resolve().is_relative_to(root)
        assert digest(path) == entry['episode']['sha256']
        with np.load(path, allow_pickle=False) as raw:
            arrays = dict(raw)
        validate_episode(arrays)
        counts[split] += 1
        steps[split] += len(arrays['actions'])
        for name, number in SOURCES.items():
            count = int(np.count_nonzero(arrays['sources'] == number))
            assert count == entry['summary']['source_counts'][name]
            sources[name] += count
        assert bool(np.any(arrays['sources'] == SOURCES['human'])) == entry['summary']['human_participated']
        if expected['task'] == 'table72':
            np.testing.assert_array_equal(arrays['actions'][:, 6:], 0.)
    assert len(list((root / 'commits').glob('*.json'))) == len(ids)
    assert dict(steps) == manifest['counts']
    result = dict(status='passed', dataset=str(root), identity=expected,
                  manifest_sha256=digest(root / 'manifest.json'), episodes=dict(counts),
                  transitions=dict(steps), sources=dict(sources), split_seeds_disjoint=True,
                  checks=['manifest and commit equality', 'all file hashes', 'all episode tensors',
                          'action source counts', 'right-arm action mask', 'disjoint episode seeds'])
    atomic_json(args.output, result)
    print(json.dumps({k: result[k] for k in ('status', 'episodes', 'transitions', 'sources')}))


if __name__ == '__main__':
    main()
