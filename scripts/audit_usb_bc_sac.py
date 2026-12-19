#!/usr/bin/env python3
"""Check online intervention provenance and paired autonomous BC/SAC evaluation."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np

from audit_usb_bc_improvement import verify_success
from nubelax_sim.dual_usb import DEFAULT_CONFIG
from nubelax_sim.episode_data import load_episode, sha256, write_json


def audit(root, kind):
    protocol = json.loads((root / 'protocol.json').read_text())
    report = json.loads((root / 'report.json').read_text())
    assert report['status'] == 'completed'
    assert protocol['config_sha256'] == sha256(DEFAULT_CONFIG)
    assert protocol['source_sha256'] == sha256(Path(__file__).with_name('train_usb_bc_sac.py'))
    criteria = json.loads(DEFAULT_CONFIG.read_text())['task']
    expected_seeds = json.loads((root / 'seed_manifest.json').read_text())
    seeds = set(next(iter(expected_seeds.values())))
    if kind == 'evaluation':
        assert report['protocol_sha256'] == sha256(root / 'protocol.json')
        expected = {(p, c, protocol['base_seed'] + i * protocol['episodes_per_condition'] + j)
                    for p in protocol['policies'] for i, c in enumerate(protocol['conditions'])
                    for j in range(protocol['episodes_per_condition'])}
        actual = {(r['policy'], r['condition'], r['seed']) for r in report['episodes']}
        assert actual == expected and len(actual) == len(report['episodes'])
        for item in protocol['policies'].values():
            checkpoint = Path(item['checkpoint'])
            assert sha256(checkpoint / 'state.msgpack') == item['state_sha256']
            assert sha256(checkpoint / 'metadata.json') == item['metadata_sha256']
    else:
        sources = json.loads((root / 'replay_sources.json').read_text())
        assert all(r['split'] == 'train' for r in sources['episodes'])
        assert not seeds & {r['seed'] for r in sources['episodes']}
        assert len({r['episode_id'] for r in sources['episodes']}) == len(sources['episodes'])
        for source in sources['sources']:
            assert sha256(source['manifest']) == source['sha256']
        for source in sources['episodes']:
            assert sha256(source['file']) == source['sha256']
        checkpoint = Path(report['checkpoint'])
        metadata = json.loads((checkpoint / 'metadata.json').read_text())
        assert sha256(checkpoint / 'state.msgpack') == metadata['state_sha256']
        assert metadata['config'] == protocol
        assert metadata['step'] == report['critic_warmup'] + report['joint_updates']
        assert report['joint_updates'] == report['env_steps'] // 4
        assert metadata['env_steps'] == report['env_steps']
        assert report['env_steps'] == sum(r['steps'] for r in report['episodes'])
        assert report['correction_transitions'] == sum(r['corrections'] for r in report['episodes'])
        assert report['assisted_successes'] == sum(r['succeed'] for r in report['episodes'])
        assert report['unassisted_successes'] == sum(r['succeed'] and not r['corrections'] for r in report['episodes'])
        warmup = json.loads((root / 'warmup.json').read_text())
        assert warmup['actor_unchanged'] and warmup['critic_max_parameter_delta'] > 0
        initialization = json.loads((root / 'initialization.json').read_text())
        assert max(initialization['mode_max_error'].values()) <= 2e-6
        assert initialization['target_equals_online']
    counts, pairs, interventions, videos = Counter(), {}, 0, {}
    for row in report['episodes']:
        assert row['seed'] in seeds
        assert sha256(root / row['file']) == row['sha256']
        arrays = load_episode(root / row['file'])
        infos = json.loads(str(arrays['infos_json']))
        meta = json.loads(str(arrays['metadata_json']))
        assert meta['seed'] == row['seed'] and meta['condition'] == row['condition']
        assert meta['synthetic'] and not meta['human_participated'] and not meta['privileged_policy']
        assert len(arrays['rewards']) == row['steps']
        assert infos[-1]['succeed'] == row['succeed']
        assert infos[-1]['termination_reason'] == row['reason']
        assert float(infos[-1]['peak_force']) == row['peak_force_N']
        assert all(i['active_port'] == 'A' for i in infos)
        verify_success(infos[-1], criteria)
        flags = arrays['has_intervention']
        if kind == 'training':
            assert int(flags.sum()) == row['corrections']
            starts = [e for e in row['events'] if e['event'] == 'takeover_start']
            ends = [e for e in row['events'] if e['event'] == 'takeover_end']
            if flags.any():
                assert len(starts) == len(ends) == 1
                start, end = starts[0], ends[0]
                assert flags[start['step']:].all() and not flags[:start['step']].any()
                assert start['timestamp_ns'] == int(arrays['observation_timestamp_ns'][start['step']])
                assert end['step'] == row['steps'] and end['timestamp_ns'] == int(arrays['observation_timestamp_ns'][-1])
                assert start['geometry'] == infos[start['step']]['geometry']
                for event in row['events']:
                    assert event['source'] == 'scripted' and event['synthetic'] and not event['human_participated']
            else:
                assert not starts and not ends
        else:
            assert not flags.any()
            assert infos[-1]['geometry'] == row['geometry']
            digest = hashlib.sha256(b''.join(arrays['obs_' + k][0].tobytes()
                for k in sorted(('state', 'wrist_1', 'wrist_2')))).hexdigest()
            assert digest == row['initial_observation_sha256']
            key = row['condition'], row['seed']
            if key in pairs:
                assert pairs[key] == digest
            pairs[key] = digest
        for index, flag in enumerate(flags):
            assert infos[index + 1]['intervention_source'] == ('scripted' if flag else 'none')
        interventions += int(flags.sum())
        counts['episodes'] += 1
        counts['transitions'] += row['steps']
    if kind == 'evaluation':
        for policy, conditions in report['summary'].items():
            for condition, values in conditions.items():
                rows = [r for r in report['episodes'] if r['policy'] == policy and r['condition'] == condition]
                assert len(rows) == values['episodes']
                assert sum(r['succeed'] for r in rows) == values['successes']
                assert dict(Counter(r['reason'] for r in rows)) == values['reasons']
                assert max(r['peak_force_N'] for r in rows) == values['peak_force_N']
                import imageio.v2 as imageio
                path = root / f'{policy}-{condition}.mp4'
                with imageio.get_reader(path) as video:
                    length = sum(1 for _ in video)
                assert length == min(rows, key=lambda r: r['seed'])['steps'] + 1
                videos[path.name] = length
    result = dict(status='passed', audited_utc=datetime.now(timezone.utc).isoformat(),
        **counts, interventions=interventions, paired_conditions=len(pairs), video_frames=videos,
        protocol_sha256=sha256(root / 'protocol.json'), auditor_sha256=sha256(__file__))
    write_json(root / 'audit.json', result)
    if kind == 'evaluation' and set(report['summary']) == {'bc', 'sac'}:
        from scipy.stats import binomtest
        comparisons = {}
        for condition in protocol['conditions']:
            groups = {name: {r['seed']: r for r in report['episodes']
                            if r['policy'] == name and r['condition'] == condition}
                      for name in ('bc', 'sac')}
            assert groups['bc'].keys() == groups['sac'].keys()
            rescued = [s for s in groups['bc'] if not groups['bc'][s]['succeed'] and groups['sac'][s]['succeed']]
            regressed = [s for s in groups['bc'] if groups['bc'][s]['succeed'] and not groups['sac'][s]['succeed']]
            hard_failures = {name: sum(not r['succeed'] and r['reason'] != 'time_limit' for r in rows.values())
                             for name, rows in groups.items()}
            discordant = len(rescued) + len(regressed)
            comparisons[condition] = dict(
                bc_successes=sum(r['succeed'] for r in groups['bc'].values()),
                sac_successes=sum(r['succeed'] for r in groups['sac'].values()),
                episodes=len(groups['bc']), rescued_seeds=rescued, regressed_seeds=regressed,
                hard_failures=hard_failures, exact_paired_two_sided_p=(
                    float(binomtest(len(rescued), discordant, .5).pvalue) if discordant else 1.))
        retention = all(comparisons[c]['sac_successes'] >= comparisons[c]['bc_successes'] - 1
                        for c in ('fixed_small', 'original'))
        small = comparisons['recovery_small']
        recovery = (small['sac_successes'] >= small['bc_successes'] + 4
                    and small['hard_failures']['sac'] <= small['hard_failures']['bc'])
        write_json(root / 'comparison.json', dict(conditions=comparisons,
            retention_gate=retention, small_recovery_gate=recovery,
            overall_gate=retention and recovery,
            recommendation='larger_simulation_validation' if retention and recovery else 'retain_bc_reference',
            note='Predeclared engineering screening gate, not a statistical guarantee or hardware approval.',
            audit_sha256=sha256(root / 'audit.json')))
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kind', choices=('training', 'evaluation'))
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    audit(args.root, args.kind)


if __name__ == '__main__':
    main()
