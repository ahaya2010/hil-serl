#!/usr/bin/env python3
"""Audit every episode/export and replay one training episode per scenario in physics."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import pickle
import traceback

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    args = parser.parse_args()
    os.environ['MUJOCO_GL'] = 'egl'
    os.environ.setdefault('JAX_PLATFORMS', 'cpu')
    from nubelax_sim.episode_data import load_episode, sha256, write_json, transitions
    from nubelax_sim.demo_provider import NEGATIVE_CASES
    from replay_sim_episode import physics_replay
    args.run_dir.mkdir(parents=True, exist_ok=False)
    root = args.dataset
    result = {'status': 'failed'}
    try:
        manifest = json.loads((root / 'manifest.json').read_text())
        splits = json.loads((root / 'split_manifest.json').read_text())
        seeds = json.loads((root / 'seed_manifest.json').read_text())
        classifier = json.loads((root / 'classifier_manifest.json').read_text())
        assert manifest['status'] == 'passed' and not manifest['infrastructure_errors']
        records = manifest['episodes']
        by_id = {r['episode_id']: r for r in records}
        assert len(by_id) == len(records) == len({r['seed'] for r in records})
        identifiers = [identifier for group in splits.values() for identifier in group]
        assert len(identifiers) == len(set(identifiers)) and set(identifiers) == set(by_id)
        actual_seeds = {r['seed'] for r in records}
        assert actual_seeds <= set(seeds['collection_attempts'])
        for group in ('gate', 'reserved_final_evaluation'):
            assert actual_seeds.isdisjoint(seeds[group])
        assert set(seeds['gate']).isdisjoint(seeds['reserved_final_evaluation'])
        assert len(seeds['reserved_final_evaluation']) == 100
        counts = Counter(r['stratum'] for r in records)
        assert counts['success'] >= manifest['quotas']['success']
        assert all(counts[k] >= manifest['quotas'][k] >= 5 for k in NEGATIVE_CASES)
        result['counts'] = dict(counts)
        result['splits'] = {name: dict(Counter(by_id[i]['stratum'] for i in ids)) for name, ids in splits.items()}
        result['transitions'] = 0
        result['zero_commands_retained'] = 0
        result['positive_observations'] = {}
        for name, ids in splits.items():
            labels = {r['episode_id']: r for r in classifier['splits'][name]}
            assert set(labels) == set(ids)
            positive = 0
            for identifier in ids:
                r = by_id[identifier]
                assert sha256(root / r['file']) == r['sha256']
                a = load_episode(root / r['file'])
                metadata = json.loads(str(a['metadata_json']))
                infos = json.loads(str(a['infos_json']))
                assert metadata['episode_id'] == identifier and metadata['seed'] == r['seed']
                assert metadata['config_sha256'] == manifest['config_sha256'] == sha256(root/'config.json')
                assert metadata['model_source_sha256'] == sha256(root/'model-source.json')
                assert len(a['rewards']) == r['steps'] and infos[-1]['succeed'] == r['succeed']
                expected_labels = [i for i, info in enumerate(infos) if info['succeed']]
                assert labels[identifier]['positive_observation_indices'] == expected_labels
                assert labels[identifier]['observations'] == r['steps'] + 1
                positive += len(expected_labels)
                result['transitions'] += r['steps']
                result['zero_commands_retained'] += int(np.sum(np.all(a['executed_actions'] == 0, axis=1)))
            result['positive_observations'][name] = positive
        result['exports'] = {}
        for name, entry in manifest['bc_exports'].items():
            assert sha256(root / entry['file']) == entry['sha256']
            with open(root / entry['file'], 'rb') as f:
                data = pickle.load(f)  # Only the local, hash-checked collector output.
            assert len(data) == entry['transitions']
            offset = 0
            expected_ids = [i for i in splits[name] if by_id[i]['succeed']]
            assert [e['episode_id'] for e in entry['episodes']] == expected_ids
            for e in entry['episodes']:
                assert e['start'] == offset and by_id[e['episode_id']]['succeed']
                a = load_episode(root / by_id[e['episode_id']]['file'])
                for expected in transitions(a):
                    actual = data[offset]
                    for key in ('actions', 'rewards', 'masks', 'dones'):
                        np.testing.assert_array_equal(actual[key], expected[key])
                    for key in ('observations', 'next_observations'):
                        for field in expected[key]:
                            np.testing.assert_array_equal(actual[key][field], expected[key][field])
                    offset += 1
                assert offset == e['stop']
            assert offset == len(data)
            result['exports'][name] = {'episodes': len(expected_ids), 'transitions': len(data)}
            del data
        # Exercise the existing pixel replay with complete training episodes.
        from nubelax.policy_schema import spaces
        from serl_launcher.data.memory_efficient_replay_buffer import MemoryEfficientReplayBuffer
        action_space, observation_space = spaces()
        selected = [by_id[i] for i in splits['train'] if by_id[i]['succeed']][:2]
        buffer = MemoryEfficientReplayBuffer(observation_space, action_space,
                                              capacity=sum(r['steps']+1 for r in selected)+8,
                                              pixel_keys=('wrist_1', 'wrist_2'))
        originals = []
        for record in selected:
            for transition in transitions(load_episode(root / record['file'])):
                buffer.insert(transition)
                originals.append(transition)
        batch = buffer.sample(32)
        # Match sampled states back to source transitions, then check both images
        # and terminal masks to detect cross-episode or one-frame shifting.
        for i in range(32):
            matches = [t for t in originals if np.array_equal(t['observations']['state'], batch['observations']['state'][i])]
            assert len(matches) == 1
            expected = matches[0]
            for key in ('observations', 'next_observations'):
                for field in expected[key]:
                    np.testing.assert_array_equal(batch[key][field][i], expected[key][field])
            for key in ('actions', 'rewards', 'masks', 'dones'):
                np.testing.assert_array_equal(batch[key][i], expected[key])
        result['existing_replay'] = {'sampled_transitions_checked': 32, 'episodes_inserted': len(selected)}
        result['physics_replays'] = []
        for case in ('success', *NEGATIVE_CASES):
            r = next(by_id[i] for i in splits['train'] if by_id[i]['stratum'] == case)
            replay = physics_replay(root / r['file'], root / 'config.json')
            result['physics_replays'].append(dict(replay, case=case))
            print(f'Physical replay passed: {case}', flush=True)
        result['status'] = 'passed'
    except Exception:
        result['traceback'] = traceback.format_exc()
        traceback.print_exc()
    write_json(args.run_dir / 'report.json', result)
    print(json.dumps(result, indent=2))
    return 0 if result['status'] == 'passed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
