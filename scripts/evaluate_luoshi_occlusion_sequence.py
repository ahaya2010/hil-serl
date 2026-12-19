#!/usr/bin/env python3
"""Every recorded observation of complete held-out insertion episodes, offline."""
import argparse
import json
import os
from pathlib import Path
import time

os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
import cv2
import numpy as np

from luoshi_env.critic_failure_data import load_rows
from luoshi_env.episodes import file_hash
from luoshi_env.images import policy_image
from luoshi_env.occlusion import aggregate_patches, evaluate_occlusions, patch_coordinates
from luoshi_env.policies import create_agent
from serl_launcher.utils.offline_training import restore_snapshot
from usb_insertion.recording import atomic_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--buffers', type=Path, required=True)
    parser.add_argument('--annotations', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--episodes', nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    metadata = json.loads((args.checkpoint/'metadata.json').read_text())
    if metadata['model'].get('architecture') != 'shared-sac-v2':
        raise ValueError('Require current shared encoder SAC checkpoint')
    if file_hash(args.checkpoint/'state.msgpack') != metadata['state_sha256']:
        raise ValueError('Checkpoint checksum mismatch')
    model = create_agent(metadata['contract'], metadata['model'])
    state, _ = restore_snapshot(args.checkpoint, model.state)
    model = model.replace(state=state)
    if model.image_keys != ('wrist_left',) and list(model.image_keys) != ['wrist_left']:
        raise ValueError('This visualization requires one wrist image')
    if model.inputs.get('visual_history', 1) != 1:
        raise ValueError('Require current-frame policy')
    split = json.loads((args.source/'split.json').read_text())
    manifest = dict(status='running', checkpoint=str(args.checkpoint.resolve()),
        checkpoint_sha256=metadata['state_sha256'], methods=['blur', 'mean'],
        metrics=['feature_mse', 'action_mse', 'q_abs_change'], patch_size=16, stride=8,
        episodes=[], hardware_used=False,
        definitions=dict(feature_mse='MSE across 256 visual encoder features, before proprioception',
            action_mse='MSE across six deterministic policy action components',
            q_abs_change='Absolute change of mean online Q1/Q2 at fixed recorded action'),
        scope='Every recorded action-paired observation from step0 to the last recorded step; no idle/prefix trimming; not all 30fps camera exposures',
        time_basis='Host observation cutoff timestamps; last duration to final next observation',
        limitation='Occlusion sensitivity, not attention probability or a USB socket detector')
    atomic_json(args.output/'manifest.json', manifest)
    began = time.monotonic()
    for eid in args.episodes:
        if eid not in split['groups']['demo_validation']:
            raise ValueError('Episode is not in frozen demonstration validation split')
        commit, rows = load_rows(args.buffers, eid, split['commit_sha256'][eid], metadata['contract'])
        annotation_path = args.annotations/(eid+'.json')
        annotation = json.loads(annotation_path.read_text())
        if annotation['commit_sha256'] != split['commit_sha256'][eid]:
            raise ValueError('Annotation is bound to another commit')
        episode = Path(commit['episode_path'])
        image_spec = metadata['contract']['images']['wrist_left']['preprocess']
        images, contexts, timestamps, ends = [], [], [], []
        for row in rows:
            step = row['infos']['step']
            path = episode/f'step-{step:06d}.npz'
            if file_hash(path) != commit['raw_steps_sha256'][path.name]:
                raise ValueError('Recorded step checksum mismatch')
            with np.load(path, allow_pickle=False) as frame:
                meta = json.loads(frame['metadata_json'].item())
                image = frame['obs_wrist_left'][0]
                if not np.array_equal(image, row['observations']['wrist_left'][0]):
                    raise ValueError('Replay and raw observation differ')
            timestamps.append(meta['observation_timing']['cutoff_monotonic_ns'])
            ends.append(meta['timing']['cutoff_monotonic_ns'])
            raw_path = (episode.parent/meta['observation_timing']['cameras']['wrist_left']['file']).resolve()
            if not raw_path.is_relative_to(episode.parent.resolve()):
                raise ValueError('Camera path escapes run')
            with np.load(raw_path, allow_pickle=False) as camera:
                raw = camera['rgb']
            if not np.array_equal(policy_image(raw, image_spec), image):
                raise ValueError('Raw image does not reproduce model input')
            context = raw.copy()
            x0, y0, x1, y1 = image_spec['crop_xyxy']
            cv2.rectangle(context, (x0, y0), (x1-1, y1-1), (0, 255, 0), 2)
            contexts.append(cv2.resize(context, (320, 240), interpolation=cv2.INTER_AREA))
            images.append(image)
        times = (np.asarray(timestamps, np.int64)-timestamps[0])/1e9
        duration = (ends[-1]-timestamps[0])/1e9
        durations = np.diff(np.r_[times, duration])
        if np.any(durations <= 0):
            raise ValueError('Nonmonotonic observation timeline')
        coords = patch_coordinates(images[0].shape)
        heatmaps = np.empty((len(rows), 2, 3, 128, 128), np.float32)
        scores = np.empty((len(rows), 2, len(coords), 3), np.float32)
        actions, q, norms = [], [], []
        for i, row in enumerate(rows):
            base = None
            for method, fill in enumerate(manifest['methods']):
                values, action, value, norm = evaluate_occlusions(model, row, fill, coords)
                scores[i, method] = values
                heatmaps[i, method] = aggregate_patches(values, coords, images[i].shape)
                if base is None:
                    base = (action, value, norm)
                else:
                    np.testing.assert_allclose(action, base[0], rtol=1e-5, atol=1e-7)
                    np.testing.assert_allclose(value, base[1], rtol=1e-5, atol=1e-7)
            actions.append(base[0]); q.append(base[1]); norms.append(base[2])
            if i % 50 == 0 or i == len(rows)-1:
                progress = dict(episode=eid,completed_frames=i+1,total_frames=len(rows),
                                elapsed_s=time.monotonic()-began)
                atomic_json(args.output/'progress.json', progress)
                print(json.dumps(progress), flush=True)
        np.savez_compressed(args.output/(eid+'.npz'), images=np.asarray(images),
            raw_context=np.asarray(contexts), heatmaps=heatmaps, patch_scores=scores,
            steps=np.arange(len(rows)), times_s=times, durations_s=durations,
            actions=np.asarray(actions), recorded_actions=np.stack([r['actions'] for r in rows]),
            q=np.asarray(q), feature_norm=np.asarray(norms), patch_coordinates=np.asarray(coords))
        manifest['episodes'].append(dict(id=eid, frames=len(rows), duration_s=duration,
            annotation_ranges=annotation['ranges'], annotation_sha256=file_hash(annotation_path),
            data_file=eid+'.npz', source_run=str(episode.parent),
            commit_sha256=split['commit_sha256'][eid], raw_matches_model_input=True))
        atomic_json(args.output/'manifest.json', manifest)
    manifest.update(status='completed', seconds=time.monotonic()-began,
                    total_frames=sum(e['frames'] for e in manifest['episodes']))
    atomic_json(args.output/'manifest.json', manifest)


if __name__ == '__main__':
    main()
