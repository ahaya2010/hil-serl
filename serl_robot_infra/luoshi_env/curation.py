#!/usr/bin/env python3
"""List, exclude or relabel recorded episodes into a NEW replay snapshot; no devices."""

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import sys
import uuid

ROOT = Path(__file__).resolve().parents[2]
from .episodes import (SCHEMAS, FOLDERS, buffer_counts, export_episode,
                                      file_hash, verify_episode_commit)
from usb_insertion.recording import atomic_json, _sync_directory


def list_episodes(buffers):
    result = []
    for marker in sorted((Path(buffers)/'commits').glob('*.json')):
        value = json.loads(marker.read_text())
        if value['schema'] not in SCHEMAS or value['episode_id'] != marker.stem:
            raise ValueError('Wrong episode commit schema/identity')
        result.append(dict(episode_id=value['episode_id'], mode=value['mode'], backend=value['backend'],
                           outcome=value['final']['outcome'],
                           counts={key:value['buffers'][key]['count'] for key in FOLDERS},
                           episode_path=value['episode_path'], reviews=value.get('reviews', [])))
    return result


def curate(buffers, output, *, exclude=(), labels=None, reason, allow_diagnostic=False):
    """Publish one complete snapshot, leaving source journals and buffers intact."""
    buffers, output = Path(buffers).resolve(), Path(output).resolve()
    labels, exclude = dict(labels or {}), set(exclude)
    if not reason.strip() or not (exclude or labels):
        raise ValueError('Supply an exclusion/label and a nonempty review reason')
    if output == buffers or buffers in output.parents or output in buffers.parents:
        raise ValueError('Review output must be a separate new buffer directory')
    if output == ROOT/'xcore' or ROOT/'xcore' in output.parents:
        raise ValueError('Output must be outside xcore')
    if not (buffers/'commits').is_dir():
        raise ValueError('Source has no commits directory')
    if output.exists():
        raise FileExistsError('Review output must be new: '+str(output))
    if exclude & labels.keys():
        raise ValueError('Cannot exclude and relabel the same episode')
    if any(value not in ('success', 'failure') for value in labels.values()):
        raise ValueError('Labels must be success or failure')
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.with_name('.'+output.name+'.building-'+uuid.uuid4().hex)
    with (buffers/'.writer.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        episodes = list_episodes(buffers)
        identifiers = {row['episode_id'] for row in episodes}
        missing = (exclude | labels.keys()) - identifiers
        if missing:
            raise ValueError('Unknown episode IDs: '+', '.join(sorted(missing)))
        created = datetime.now(timezone.utc).isoformat()
        audit = dict(schema='luoshi-review-v2', created_at_utc=created,
                     source_buffers=str(buffers), reason=reason, excluded=sorted(exclude),
                     labels=labels, source_commits_sha256={})
        parent = buffers/'curation.json'
        if parent.exists():
            audit['parent_curation_sha256'] = file_hash(parent)
        try:
            staging.mkdir()
            for folder in (*FOLDERS, 'commits'):
                (staging/folder).mkdir()
            identity = None
            for row in episodes:
                identifier = row['episode_id']
                marker = buffers/'commits'/(identifier+'.json')
                checksum = file_hash(marker)
                audit['source_commits_sha256'][identifier] = checksum
                if identifier in exclude:
                    continue
                manifest, data = verify_episode_commit(row['episode_path'], buffers,
                                                       allow_diagnostic=allow_diagnostic)
                del data  # Keep memory bounded to a single episode.
                if identity is not None and identity != manifest['contract_sha256']:
                    raise ValueError('Mixed replay contracts')
                identity = manifest['contract_sha256']
                if identifier in labels:
                    review = dict(outcome=labels[identifier], reason=reason,
                                  reviewed_at_utc=created, source_commit_sha256=checksum)
                    export_episode(row['episode_path'], staging,
                                   reviews=[*manifest.get('reviews', []), review])
                else:
                    for folder in FOLDERS:
                        entry = manifest['buffers'][folder]
                        target = staging/entry['file']
                        shutil.copyfile(buffers/entry['file'], target)
                        with target.open('rb') as stream:
                            os.fsync(stream.fileno())
                        if file_hash(target) != entry['sha256']:
                            raise ValueError('Replay copy checksum mismatch')
                    atomic_json(staging/'commits'/marker.name, manifest)
            audit.update(status='passed', buffer_counts=buffer_counts(staging),
                         retained=sorted(identifiers-exclude))
            atomic_json(staging/'curation.json', audit)
            for folder in (*FOLDERS, 'commits'):
                _sync_directory(staging/folder)
            _sync_directory(staging)
            if output.exists():
                raise FileExistsError('Review output was created by another writer')
            staging.rename(output)
            _sync_directory(output.parent)
        finally:
            if staging.exists():
                shutil.rmtree(staging)
    return audit


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--buffers', type=Path, required=True)
    parser.add_argument('--list', action='store_true', help='List committed episode IDs and effective labels')
    parser.add_argument('--output', type=Path, help='New buffer directory, never the input')
    parser.add_argument('--exclude', action='append', default=[], metavar='EPISODE_ID')
    parser.add_argument('--label', action='append', default=[], metavar='EPISODE_ID=success|failure')
    parser.add_argument('--reason', help='Human reason recorded in the review history')
    parser.add_argument('--allow-diagnostic', '--allow-synthetic', action='store_true')
    args = parser.parse_args(argv)
    if args.list:
        if args.output or args.exclude or args.label:
            parser.error('--list cannot be combined with review mutations')
        if not (args.buffers/'commits').is_dir():
            parser.error('Source has no commits directory')
        result = list_episodes(args.buffers)
    else:
        if args.output is None or not args.reason:
            parser.error('Review requires --output and --reason')
        labels = {}
        for item in args.label:
            identifier, separator, outcome = item.rpartition('=')
            if not separator or not identifier or identifier in labels:
                parser.error('Expected one unique EPISODE_ID=success|failure per --label')
            labels[identifier] = outcome
        result = curate(args.buffers, args.output, exclude=args.exclude, labels=labels,
                        reason=args.reason, allow_diagnostic=args.allow_diagnostic)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
