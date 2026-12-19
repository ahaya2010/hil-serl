#!/usr/bin/env python3
"""Audit simulated correction provenance, replay exports and actual buffer sampling."""

import argparse
import json
from pathlib import Path
import pickle

import numpy as np

from nubelax.policy_schema import spaces
from nubelax_sim.episode_data import load_episode, sha256, transitions, write_json
from serl_launcher.data.memory_efficient_replay_buffer import MemoryEfficientReplayBuffer
from serl_launcher.utils.offline_training import load_demonstrations


def equal_row(actual, expected, correction=False):
    for key in ('actions', 'rewards', 'masks', 'dones'):
        np.testing.assert_array_equal(actual[key], True if key == 'dones' and correction else expected[key])
    for key in ('observations', 'next_observations'):
        for name in expected[key]:
            np.testing.assert_array_equal(actual[key][name], expected[key][name])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--physics', action='store_true', help='Re-simulate one episode per port/severity')
    args = parser.parse_args()
    root = args.root
    manifest = json.loads((root / 'manifest.json').read_text())
    assert manifest['status'] == 'passed'
    assert manifest['synthetic'] and not manifest['human_participated']
    assert sha256(root / 'config.json') == manifest['config_sha256']
    ids, seeds, samples = set(), set(), []
    replayed = set()
    count = corrected = 0
    for split, export in manifest['bc_exports'].items():
        # Use the same validated loading path as the existing online learner.
        if not export['transitions']:
            continue
        demos, provenance = load_demonstrations(root / export['file'], expected_split=split)
        assert len(demos) == export['transitions']
        offset = 0
        for row in [r for r in manifest['episodes'] if r['split'] == split]:
            assert row['episode_id'] not in ids and row['seed'] not in seeds
            ids.add(row['episode_id'])
            seeds.add(row['seed'])
            assert sha256(root / row['file']) == row['sha256']
            assert sha256(root / row['online_file']) == row['online_sha256']
            arrays = load_episode(root / row['file'])
            infos = json.loads(str(arrays['infos_json']))
            metadata = json.loads(str(arrays['metadata_json']))
            assert metadata['synthetic'] and not metadata['human_participated']
            case = (row['port'], row['category'])
            if args.physics and case not in replayed:
                from nubelax_sim.dual_usb import DualUSBEnv
                env = DualUSBEnv(target_port=row['port'], config_path=root / 'config.json')
                env.physics.render_images = False
                try:
                    observation, _ = env.reset(seed=row['seed'], options=metadata['reset_options'])
                    np.testing.assert_allclose(observation['state'], arrays['obs_state'][0], atol=1e-6, rtol=0)
                    for index, action in enumerate(arrays['policy_actions']):
                        if arrays['has_intervention'][index]:
                            env.set_intervention(arrays['intervention_actions'][index], source='scripted')
                        observation, reward, terminal, truncated, info = env.step(action)
                        np.testing.assert_allclose(observation['state'], arrays['obs_state'][index + 1], atol=1e-6, rtol=0)
                        np.testing.assert_array_equal(info['executed_action'], arrays['executed_actions'][index])
                        assert reward == arrays['rewards'][index]
                        assert terminal == arrays['terminated'][index] and truncated == arrays['truncated'][index]
                        assert info['observation_timestamp_ns'] == arrays['observation_timestamp_ns'][index + 1]
                    replayed.add(case)
                finally:
                    env.close()
            with (root / row['online_file']).open('rb') as stream:
                online = pickle.load(stream)
            expected = list(transitions(arrays))
            assert len(online) == row['steps'] == len(expected)
            indices = np.flatnonzero(arrays['has_intervention'])
            assert len(indices) == row['corrections']
            if len(indices):
                start, end = row['events']
                assert start['step'] == indices[0] and end['step'] == len(expected)
                assert start['timestamp_ns'] == int(arrays['observation_timestamp_ns'][indices[0]])
                assert end['timestamp_ns'] == int(arrays['observation_timestamp_ns'][-1])
                np.testing.assert_array_equal(indices, np.arange(indices[0], len(expected)))
                assert indices[0] > 0
            for index, transition in enumerate(expected):
                equal_row(online[index], transition)
                assert infos[index + 1]['substeps'] > 0
                assert infos[index + 1]['intervention_source'] == ('scripted' if index in indices else 'none')
                if arrays['has_intervention'][index]:
                    equal_row(demos[offset], transition, correction=True)
                    offset += 1
            assert bool(infos[-1]['succeed']) == row['succeed']
            count += len(expected)
            corrected += len(indices)
            if len(indices):
                samples.append(dict(expected[int(indices[0])], dones=True))
            del online, expected, arrays
        assert offset == len(demos)
        del demos
    assert ids == set(sum(manifest['splits'].values(), []))
    assert count == manifest['transitions'] and corrected == manifest['corrections']
    action_space, observation_space = spaces()
    for row in samples:
        buffer = MemoryEfficientReplayBuffer(observation_space, action_space, capacity=4,
                                            pixel_keys=('wrist_1', 'wrist_2'))
        buffer.insert(row)
        batch = buffer.sample(1)
        actual = {key: ({k: np.asarray(v)[0] for k, v in value.items()}
                        if hasattr(value, 'items') else np.asarray(value)[0])
                  for key, value in batch.items()}
        equal_row(actual, row)
    result = dict(status='passed', episodes=len(ids), transitions=count, corrections=corrected,
                  replay_sample_checks=len(samples), physics_replayed_cases=len(replayed), manifest_sha256=sha256(root / 'manifest.json'),
                  checks=['episode hashes', 'real physics substeps', 'synthetic provenance',
                          'takeover boundaries', 'episode-disjoint splits', 'all exported frame pairs and actions',
                          'learner demo loader', 'memory efficient replay sampling'])
    write_json(root / 'audit.json', result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
