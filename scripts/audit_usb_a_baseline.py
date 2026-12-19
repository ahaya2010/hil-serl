#!/usr/bin/env python3
"""Read-only verification of paired A-station trajectories and result counts."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from nubelax_sim.episode_data import load_episode, sha256, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    root = args.root
    protocol = json.loads((root/'protocol.json').read_text())
    report = json.loads((root/'report.json').read_text())
    assert report['status'] == 'completed'
    assert sha256(root/'protocol.json') == report['protocol_sha256']
    assert sha256(protocol['task_config']) == protocol['task_config_sha256']
    checkpoint = Path(protocol['checkpoint'])
    assert sha256(checkpoint/'state.msgpack') == protocol['state_sha256']
    assert sha256(checkpoint/'metadata.json') == protocol['metadata_sha256']
    assert sha256(Path(__file__).with_name('check_usb_a_baseline.py')) == protocol['source_sha256']
    by_key = {(r['condition'],r['policy'],r['seed']):r for r in report['episodes']}
    expected = {(c,p,s) for c,v in protocol['conditions'].items() for p in ('expert','bc') for s in v['seeds']}
    assert set(by_key) == expected and len(by_key) == len(report['episodes'])
    steps, pairs, max_lsb = 0, 0, 0
    for condition, specification in protocol['conditions'].items():
        for seed in specification['seeds']:
            initial = None
            for policy in ('expert','bc'):
                row = by_key[condition,policy,seed]
                assert 'error' not in row
                path = root/row['file']
                assert sha256(path) == row['sha256']
                arrays = load_episode(path)
                metadata = json.loads(str(arrays['metadata_json']))
                infos = json.loads(str(arrays['infos_json']))
                assert metadata['provider'] == policy and metadata['seed'] == seed
                assert metadata['privileged_policy'] == (policy=='expert')
                assert len(arrays['rewards']) == row['steps']
                assert not arrays['has_intervention'].any()
                assert all(i['intervention_source']=='none' for i in infos)
                assert all(i['active_port']=='A' for i in infos)
                assert all(i['substeps']>0 for i in infos[1:])
                assert infos[-1]['succeed'] == row['succeed']
                assert infos[-1]['termination_reason'] == row['reason']
                assert infos[-1]['geometry'] == row['geometry']
                if row['succeed']:
                    g = row['geometry']; criteria = protocol['success_criteria']
                    assert g['depth_m'] >= criteria['success_depth_m']
                    assert g['lateral_m'] <= criteria['success_lateral_m']
                    assert g['tilt_rad'] <= criteria['success_tilt_rad']
                    assert g['yaw_rad'] <= criteria['success_yaw_rad']
                    assert infos[-1]['success_hold_s'] >= criteria['hold_s']-1e-9
                if condition == 'fixed_small':
                    options = metadata['reset_options']
                    assert options['fixed_scene'] and options['orientation_offset']==[0.,0.,0.]
                    assert np.linalg.norm(options['tip_offset'][:2]) <= .002
                    assert all(np.all(np.asarray(v)==0) for v in infos[0]['randomization']['socket_offsets'].values())
                current = {k:arrays['obs_'+k][0].copy() for k in ('state','wrist_1','wrist_2')}
                if initial is None:
                    initial = current
                else:
                    np.testing.assert_array_equal(initial['state'],current['state'])
                    max_lsb = max(max_lsb,*(int(np.abs(initial[k].astype(int)-current[k].astype(int)).max())
                                           for k in ('wrist_1','wrist_2')))
                    pairs += 1
                steps += row['steps']
            for policy in ('expert','bc'):
                selected = [r for r in report['episodes'] if r['condition']==condition and r['policy']==policy]
                assert report['summary'][condition][policy]['successes'] == sum(r['succeed'] for r in selected)
    import imageio.v2 as imageio
    videos = {}
    for condition, specification in protocol['conditions'].items():
        for policy in ('expert','bc'):
            path = root/f'{condition}-{policy}.mp4'
            with imageio.get_reader(path) as reader:
                frames = sum(1 for _ in reader)
            assert frames == by_key[condition,policy,specification['seeds'][0]]['steps']+1
            videos[path.name] = frames
    result = dict(status='passed', audited_utc=datetime.now(timezone.utc).isoformat(),
                  episodes=len(by_key), transitions=steps, paired_initial_states=pairs,
                  maximum_initial_rgb_difference_lsb=max_lsb, video_frames=videos,
                  protocol_sha256=sha256(root/'protocol.json'),report_sha256=sha256(root/'report.json'))
    write_json(root/'audit.json',result)
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    main()
