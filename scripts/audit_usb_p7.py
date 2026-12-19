#!/usr/bin/env python3
"""Cross-check frozen USB evaluation reports, traces and paired initial observations."""

import argparse
import json
from pathlib import Path

import numpy as np

from evaluate_usb_p7 import sha256, summarize, write_json


def read(path):
    return json.loads(path.read_text())


def audit(root):
    protocol, bindings = read(root/'protocol.json'), read(root/'bindings.json')
    assert bindings['protocol_sha256'] == sha256(root/'protocol.json')
    seeds = protocol['conditions']['L1']
    first_observations, first_scenes, initial_hashes, results = {}, {}, {}, {}
    for name, binding in bindings['policies'].items():
        folder = root/'L1'/name
        report = read(folder/'report.json')
        assert report['status'] == 'completed', name
        assert report['bindings_sha256'] == sha256(root/'bindings.json'), name
        assert report['protocol_sha256'] == sha256(root/'protocol.json'), name
        assert [e['seed'] for e in report['episodes']] == seeds, name
        assert report['overall'] == summarize(report['episodes']), name
        for checkpoint in binding.get('checkpoints', {}).values():
            path = Path(checkpoint['path'])
            assert sha256(path/'state.msgpack') == checkpoint['state_sha256']
            assert sha256(path/'metadata.json') == checkpoint['metadata_sha256']
        steps, camera_hashes, max_command = 0, {k: set() for k in ('wrist_1', 'wrist_2')}, 0.
        videos = []
        for index, episode in enumerate(report['episodes']):
            seed = episode['seed']
            assert episode['station'] == ('A' if seed % 2 == 0 else 'B')
            traces = [json.loads(line) for line in (folder/f'{seed}.jsonl').read_text().splitlines()]
            assert len(traces) == episode['steps'] > 0, (name, seed)
            assert [t['step'] for t in traces] == list(range(episode['steps']))
            assert traces[-1]['succeed'] == episode['succeed']
            assert traces[-1]['reason'] == episode['reason']
            initial = traces[0]
            initial_hashes.setdefault(seed, {})[name] = initial['rgb_sha256']
            if seed in first_observations:
                previous = first_observations[seed]
                np.testing.assert_array_equal(initial['state'], previous['state'])
                assert episode['randomization'] == first_scenes[seed], (name, seed, 'scene differs')
            else:
                first_observations[seed] = initial
                first_scenes[seed] = episode['randomization']
            for trace in traces:
                assert trace['intervention_source'] == 'none'
                proposed, executed = np.asarray(trace['proposed_action']), np.asarray(trace['executed_action'])
                assert proposed.shape == executed.shape == (6,)
                assert np.isfinite(proposed).all() and np.isfinite(executed).all()
                assert np.max(np.abs(executed)) <= 1.000001
                max_command = max(max_command, float(np.max(np.abs(proposed))))
                for key in camera_hashes:
                    camera_hashes[key].add(trace['rgb_sha256'][key])
            steps += len(traces)
            if index < 2:
                import imageio_ffmpeg
                video = folder/f'{seed}.mp4'
                count, duration = imageio_ffmpeg.count_frames_and_secs(str(video))
                assert count == episode['steps'], (name, seed, 'video/trace count differs')
                videos.append(dict(path=str(video.resolve()), frames=count, seconds=duration, sha256=sha256(video)))
        results[name] = dict(episodes=len(seeds), transitions=steps, interventions=0,
                             distinct_camera_frames={k: len(v) for k, v in camera_hashes.items()},
                             max_absolute_proposed_command=max_command, videos=videos,
                             report_sha256=sha256(folder/'report.json'))
    differences = {seed: values for seed, values in initial_hashes.items()
                   if any(len({v[key] for v in values.values()}) > 1 for key in ('wrist_1', 'wrist_2'))}
    return dict(status='passed_with_rendering_note' if differences else 'passed', policies=results,
                paired_initial_observations_exact=not differences,
                paired_initial_robot_states_exact=True, paired_initial_scene_randomization_exact=True,
                initial_rgb_difference_seeds=sorted(differences), initial_rgb_variants=differences,
                rendering_note='This run has unequal initial image hashes for the listed seeds; '
                               'differences are retained, not removed or treated as identical. '
                               'See render-diagnostic/variants-report.json for post-hoc pixel measurements.' if differences else None,
                paired_seeds=len(first_observations), total_episodes=sum(r['episodes'] for r in results.values()),
                total_transitions=sum(r['transitions'] for r in results.values()),
                protocol_sha256=sha256(root/'protocol.json'), bindings_sha256=sha256(root/'bindings.json'),
                scope='Input/action provenance and artifact consistency, not proof of visual causality or task quality')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.run_dir)
    write_json(args.run_dir/'audit.json', report)
    print(json.dumps({key: report[key] for key in ('status', 'total_episodes', 'total_transitions', 'paired_initial_observations_exact')}))


if __name__ == '__main__':
    main()
