#!/usr/bin/env python3
"""Freeze a BC demo split plus audited online episodes without copying images."""
import argparse
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'serl_robot_infra'))
from luoshi_env.episodes import file_hash
from luoshi_env.sac_data import make_split
from luoshi_env.training_ranges import load_ranges, FILENAME
from usb_insertion.recording import atomic_json


def prepare(checkpoint, demos, online, audit_path, output):
    checkpoint, demos, online, output = map(Path, (checkpoint, demos, online, output))
    metadata = json.loads((checkpoint / 'metadata.json').read_text())
    audit = json.loads(Path(audit_path).read_text())
    if audit['status'] != 'completed':
        raise ValueError('Audit must finish first')
    frozen = metadata['training_data']['frozen_split']
    selected = {eid: (demos, sha) for eid, sha in frozen['commit_sha256'].items()}
    for row in audit['results']:
        if not row['eligible']:
            continue
        eid = row['episode_id']
        if eid in selected:
            raise ValueError('Duplicate demo/online episode: ' + eid)
        selected[eid] = (online, row['commit_sha256'])
    if output.exists():
        raise ValueError('Choose a new immutable view directory')
    staged = output.with_name(output.name + '.preparing')
    staged.mkdir(parents=True, exist_ok=False)
    try:
        (staged / 'commits').mkdir()
        provenance = {}
        for eid, (source, expected) in sorted(selected.items()):
            marker = source / 'commits' / (eid + '.json')
            if file_hash(marker) != expected:
                raise ValueError('Source changed since audit/BC split: ' + eid)
            manifest = json.loads(marker.read_text())
            if manifest['contract_sha256'] != metadata['contract_sha256']:
                raise ValueError('Incompatible contract: ' + eid)
            if manifest['final']['outcome'] not in ('success', 'failure'):
                raise ValueError('Incomplete episode: ' + eid)
            shutil.copyfile(marker, staged / 'commits' / marker.name)
            for entry in manifest['buffers'].values():
                relative = Path(entry['file'])
                if relative.is_absolute() or '..' in relative.parts:
                    raise ValueError('Invalid buffer path')
                target = (source / relative).resolve(strict=True)
                if file_hash(target) != entry['sha256']:
                    raise ValueError('Buffer hash mismatch: ' + str(target))
                link = staged / relative
                link.parent.mkdir(exist_ok=True)
                link.symlink_to(target)
            provenance[eid] = dict(source_marker=str(marker.resolve()), commit_sha256=expected,
                                   mode=manifest['mode'], outcome=manifest['final']['outcome'])
        ranges = load_ranges(demos)
        if ranges:
            ranges = dict(ranges, episodes={k: v for k, v in ranges['episodes'].items() if k in selected})
            atomic_json(staged / FILENAME, ranges)
        split = make_split(audit, metadata, staged)
        atomic_json(staged / 'sac-split.json', split)
        atomic_json(staged / 'online-audit.json', audit)
        atomic_json(staged / 'view.json', dict(schema='luoshi-sac-readonly-view-v1',
            checkpoint=str(checkpoint.resolve()), metadata_sha256=file_hash(checkpoint / 'metadata.json'),
            sources=provenance, writable_collection_pool=False,
            note='Frozen commits and linked buffer files; keep source pools. Not a recording destination.'))
        staged.rename(output)
    except BaseException:
        shutil.rmtree(staged)
        raise
    return dict(output=str(output.resolve()), episodes=len(selected),
                demo_train=len(split['demo_train']), demo_validation=len(split['demo_validation']),
                demo_test=len(split['demo_test']), online_train=len(split['online_train']),
                online_validation=len(split['online_validation']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'demos', 'online', 'audit', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.checkpoint, args.demos, args.online, args.audit, args.output), indent=2))


if __name__ == '__main__':
    main()
