#!/usr/bin/env python3
"""Audit targeted BC labels or independent rollout results against full trajectories."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np

from nubelax_sim.dual_usb import DEFAULT_CONFIG
from nubelax_sim.episode_data import load_episode, sha256, write_json


def verify_success(info, criteria):
    if info['succeed']:
        geometry = info['geometry']
        assert geometry['depth_m'] >= criteria['success_depth_m']
        assert geometry['lateral_m'] <= criteria['success_lateral_m']
        assert geometry['tilt_rad'] <= criteria['success_tilt_rad']
        assert geometry['yaw_rad'] <= criteria['success_yaw_rad']
        assert info['success_hold_s'] >= criteria['hold_s'] - 1e-9


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kind', choices=['dataset', 'evaluation'])
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    root = args.root
    criteria = json.loads(DEFAULT_CONFIG.read_text())['task']
    doc = json.loads((root / ('manifest.json' if args.kind == 'dataset' else 'report.json')).read_text())
    assert doc['status'] == ('passed' if args.kind == 'dataset' else 'completed')
    protocol = json.loads((root / 'protocol.json').read_text())
    assert protocol['config_sha256'] == sha256(DEFAULT_CONFIG)
    assert protocol['source_sha256'] == sha256(Path(__file__).with_name('improve_usb_bc.py'))
    if args.kind == 'dataset':
        assert sha256(Path(doc['checkpoint']) / 'state.msgpack') == doc['checkpoint_sha256']
        expected = json.loads((root / 'seed_manifest.json').read_text())['collection_attempts']
        assert sorted(r['seed'] for r in doc['episodes']) == sorted(expected)
    else:
        assert doc['protocol_sha256'] == sha256(root / 'protocol.json')
        expected = {(policy, condition, seed) for policy in protocol['policies']
                    for condition, seeds in protocol['conditions'].items() for seed in seeds}
        actual = {(r['policy'], r['condition'], r['seed']) for r in doc['episodes']}
        assert actual == expected and len(actual) == len(doc['episodes'])
        for value in protocol['policies'].values():
            path = Path(value['checkpoint'])
            assert sha256(path / 'state.msgpack') == value['state_sha256']
            assert sha256(path / 'metadata.json') == value['metadata_sha256']
    pair_hashes, episode_count, transition_count = {}, 0, 0
    exports = {}
    if args.kind == 'dataset':
        split_ids = [set(e['episode_id'] for e in v['episodes']) for v in doc['bc_exports'].values()]
        assert sum(len(v) for v in split_ids) == len(set.union(*split_ids))
        for split, value in doc['bc_exports'].items():
            path = root / value['file']
            assert sha256(path) == value['sha256']
            with path.open('rb') as stream:
                exports[split] = pickle.load(stream)
            assert len(exports[split]) == value['transitions']
    for row in doc['episodes']:
        path = root / row['file']
        assert sha256(path) == row['sha256']
        arrays = load_episode(path)
        infos = json.loads(str(arrays['infos_json']))
        meta = json.loads(str(arrays['metadata_json']))
        assert meta['seed'] == row['seed']
        assert len(arrays['rewards']) == row['steps']
        assert infos[-1]['succeed'] == row['succeed']
        assert infos[-1]['termination_reason'] == row['reason']
        assert infos[-1]['geometry'] == row['geometry']
        assert all(i['active_port'] == 'A' for i in infos)
        assert all(i['substeps'] > 0 for i in infos[1:])
        verify_success(infos[-1], criteria)
        if args.kind == 'dataset':
            assert meta['synthetic'] and not meta['human_participated']
            selected = (np.ones(row['steps'], dtype=bool) if row['category'] == 'full_expert'
                        else arrays['has_intervention'])
            if row['category'] == 'bc_correction':
                assert selected.sum() == row['corrections']
                starts = [e for e in row['events'] if e['event'] == 'takeover_start']
                assert len(starts) == 1 and starts[0]['step'] == np.flatnonzero(selected)[0]
                assert starts[0]['timestamp_ns'] == int(arrays['observation_timestamp_ns'][starts[0]['step']])
                assert all(i['intervention_source'] == 'scripted' for i, flag in zip(infos[1:], selected) if flag)
            entries = [e for e in doc['bc_exports'][row['split']]['episodes'] if e['episode_id'] == row['episode_id']]
            if row['succeed']:
                assert len(entries) == 1
                entry = entries[0]
                assert entry['source_indices'] == np.flatnonzero(selected).tolist()
                records = exports[row['split']][entry['start']:entry['stop']]
                assert len(records) == int(selected.sum())
                for index, record in zip(entry['source_indices'], records):
                    np.testing.assert_array_equal(record['actions'], arrays['executed_actions'][index])
                    assert record['dones'] and record['masks'] == float(not arrays['terminated'][index])
                    for key in ('state', 'wrist_1', 'wrist_2'):
                        np.testing.assert_array_equal(record['observations'][key], arrays['obs_' + key][index])
                        np.testing.assert_array_equal(record['next_observations'][key], arrays['obs_' + key][index + 1])
            else:
                assert not entries
        else:
            assert not arrays['has_intervention'].any() and not meta['privileged_policy']
            assert all(i['intervention_source'] == 'none' for i in infos)
            digest = hashlib.sha256(b''.join(arrays['obs_' + k][0].tobytes()
                                             for k in sorted(('state', 'wrist_1', 'wrist_2')))).hexdigest()
            assert digest == row['initial_observation_sha256']
            key = row['condition'], row['seed']
            if key in pair_hashes:
                assert digest == pair_hashes[key]
            pair_hashes[key] = digest
        episode_count += 1
        transition_count += row['steps']
    videos = {}
    if args.kind == 'evaluation':
        for policy, conditions in doc['summary'].items():
            for condition, value in conditions.items():
                rows = [r for r in doc['episodes'] if r['policy'] == policy and r['condition'] == condition]
                assert len(rows) == value['episodes']
                assert sum(r['succeed'] for r in rows) == value['successes']
                assert value['success_rate'] == value['successes'] / len(rows)
                assert dict(Counter(r['reason'] for r in rows)) == value['reasons']
                assert max(r['peak_force_N'] for r in rows) == value['peak_force_N']
                import imageio.v2 as imageio
                video_path = root / f'{policy}-{condition}.mp4'
                with imageio.get_reader(video_path) as video:
                    count = sum(1 for _ in video)
                first = next(r for r in rows if r['seed'] == protocol['conditions'][condition][0])
                assert count == first['steps'] + 1
                videos[video_path.name] = count
    result = dict(status='passed', audited_utc=datetime.now(timezone.utc).isoformat(),
                  episodes=episode_count, transitions=transition_count,
                  labeled_transitions={s: len(v) for s, v in exports.items()},
                  paired_initial_conditions=len(pair_hashes), video_frames=videos,
                  protocol_sha256=sha256(root / 'protocol.json'))
    write_json(root / 'audit.json', result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
