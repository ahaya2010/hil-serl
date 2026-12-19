#!/usr/bin/env python3
"""Verify successful demos and freeze an episode-disjoint BC split; no hardware IO."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing as mp
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for package in ('serl_robot_infra', 'serl_launcher', 'examples'):
    sys.path.insert(0, str(ROOT/package))

import numpy as np

from luoshi_env.episodes import digest, file_hash
from luoshi_env.session_config import load, deployment, contract
from luoshi_env.verification import verify
from usb_insertion.recording import atomic_json


def split_episodes(ids, validation_count, test_count, min_training, seed):
    if min(validation_count, test_count, min_training) < 1 or len(ids) != len(set(ids)):
        raise ValueError('Require positive counts and unique episode IDs')
    if len(ids) < validation_count + test_count + min_training:
        raise ValueError(f'Need at least {validation_count + test_count + min_training} '
                         f'successful demos; found {len(ids)}')
    ids = sorted(ids)
    np.random.default_rng(seed).shuffle(ids)
    return dict(training_episode_ids=sorted(ids[validation_count+test_count:]),
                validation_episode_ids=sorted(ids[:validation_count]),
                test_episode_ids=sorted(ids[validation_count:validation_count+test_count]))


def verify_candidate(eid, path, manifest, checksum, buffers, output):
    episode = Path(manifest['episode_path'])
    if not (episode/'session.json').is_file():
        raise ValueError('Missing original episode: '+eid)
    verify(episode.parent, buffers, output/'verify'/eid)
    if file_hash(path) != checksum:
        raise ValueError('Commit changed during verification: '+eid)
    return eid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--buffers', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--validation-count', type=int, default=5)
    parser.add_argument('--test-count', type=int, default=5)
    parser.add_argument('--min-training', type=int, default=20)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--workers', type=int, default=1,
                        help='Parallel offline verification processes (1-4); no hardware IO')
    args = parser.parse_args()
    if not 1 <= args.workers <= 4:
        parser.error('--workers must be between 1 and 4')
    config = load(args.config)
    arms, cameras = deployment(config, 'live')  # Parses configuration only.
    expected = digest(contract(config, 'live', arms, cameras))
    candidates, skipped = {}, []
    for path in sorted((args.buffers/'commits').glob('*.json')):
        manifest = json.loads(path.read_text())
        if manifest['contract_sha256'] != expected:
            raise ValueError('Replay does not match the configured live contract')
        if manifest['mode'] != 'demo' or manifest['final']['outcome'] != 'success':
            skipped.append(manifest['episode_id'])
            continue
        if manifest['buffers']['demo_buffer']['count'] <= 0:
            raise ValueError('Successful demo has no eligible human demonstrations')
        candidates[manifest['episode_id']] = (path, manifest, file_hash(path))
    groups = split_episodes(list(candidates), args.validation_count,
                            args.test_count, args.min_training, args.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        if args.workers == 1:
            for eid, (path, manifest, checksum) in candidates.items():
                verify_candidate(eid,path,manifest,checksum,args.buffers,args.output)
        else:
            with ProcessPoolExecutor(max_workers=args.workers,
                                     mp_context=mp.get_context('spawn')) as executor:
                futures = [executor.submit(verify_candidate,eid,path,manifest,checksum,
                                           args.buffers,args.output)
                           for eid,(path,manifest,checksum) in candidates.items()]
                try:
                    for done,future in enumerate(as_completed(futures),1):
                        print(f'Verified {done}/{len(candidates)}: {future.result()}',flush=True)
                except BaseException:
                    for future in futures:
                        future.cancel()
                    raise
        # Recheck all identities at publication, not only each worker's finish.
        for eid,(path,manifest,checksum) in candidates.items():
            if file_hash(path) != checksum:
                raise ValueError('Commit changed before split publication: '+eid)
        spec = dict(schema='luoshi-learning-split-v1', seed=args.seed,
                    method='seeded whole-episode shuffle; same-scene development split, not target-position generalization',
                    **groups, commit_sha256={eid:value[2] for eid,value in candidates.items()})
        atomic_json(args.output/'split.json', spec)
        atomic_json(args.output/'report.json', dict(status='passed', robot_connected=False,
            successful_episodes=len(candidates), skipped_non_demo_or_non_success=skipped,
            counts={k:len(v) for k,v in groups.items()}, contract_sha256=expected))
    except Exception as exc:
        atomic_json(args.output/'report.json',dict(status='failed',robot_connected=False,
                    error=f'{type(exc).__name__}: {exc}',split_published=False))
        raise
    print('Frozen split:', args.output/'split.json')


if __name__ == '__main__':
    main()
