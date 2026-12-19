#!/usr/bin/env python3
"""Restore prior archive links and finish a byte-verified, copy-only backup.

Never deletes a source or destination data directory. Replaces an old archive
symlink only after restoring a complete, verified real directory on the SSD.
"""
import argparse
from contextlib import ExitStack
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

from archive_luoshi_runs import (
    atomic_json, copy_verified, sha256, snapshot, sync_directory, sync_filesystem,
)


def copy_tree_verified(source, destination, manifest, expected=None):
    before = snapshot(source)
    if expected is not None and set(expected) != set(before):
        raise ValueError('Restore source differs from original manifest inventory')
    destination.mkdir(parents=True, exist_ok=True)
    if destination.is_symlink():
        raise ValueError('Copy target must be a real directory')
    last = time.monotonic()
    copied = 0
    with manifest.open('w') as stream:
        for index, (relative, info) in enumerate(sorted(before.items()), 1):
            digest = copy_verified(source / relative, destination / relative)
            if expected is not None and (
                    expected[relative]['sha256'] != digest or expected[relative]['bytes'] != info[0]):
                raise ValueError('Restore differs from original SHA256: ' + relative)
            stream.write(json.dumps(dict(path=relative, bytes=info[0], sha256=digest)) + '\n')
            copied += info[0]
            if time.monotonic() - last > 30:
                print(json.dumps(dict(phase='copy_verified', run=source.name,
                    files=index, total_files=len(before), gib=round(copied / 2**30, 2))), flush=True)
                last = time.monotonic()
        stream.flush()
        os.fsync(stream.fileno())
    for base, _, _ in os.walk(source, topdown=False):
        target = destination / Path(base).relative_to(source)
        target.mkdir(parents=True, exist_ok=True)
        shutil.copystat(base, target)
    if snapshot(source) != before:
        raise ValueError('Source changed during copy; both sides retained')
    after = snapshot(destination)
    if set(before) != set(after) or any(before[k][:2] != after[k][:2] for k in before):
        raise ValueError('Copy inventory differs; both sides retained')
    sync_filesystem(destination)
    return dict(files=len(before), bytes=copied, source=str(source), destination=str(destination),
                manifest=str(manifest), manifest_sha256=sha256(manifest))


def restore_link(link, archived, audit, original_audit):
    if not link.is_symlink() or link.resolve() != archived.resolve():
        raise ValueError('Unexpected restore link')
    receipt = json.loads((original_audit / (link.name + '.json')).read_text())
    if receipt['status'] != 'passed':
        raise ValueError('Prior migration did not finish; inspect before restoration')
    manifest = Path(receipt['manifest'])
    if sha256(manifest) != receipt['manifest_sha256']:
        raise ValueError('Prior hash manifest changed')
    expected = {row['path']: row for row in map(json.loads, manifest.read_text().splitlines())}
    temporary = link.with_name('.' + link.name + '.restore-copy')
    saved_link = link.with_name('.' + link.name + '.restore-old-link')
    if saved_link.exists() or saved_link.is_symlink():
        raise ValueError('Interrupted link switch requires inspection')
    result = copy_tree_verified(archived, temporary, audit / (link.name + '.restore.sha256.jsonl'), expected)
    result.update(status='verified_before_restore', original_path=str(link))
    atomic_json(audit / (link.name + '.restore.json'), result)
    os.rename(link, saved_link)
    try:
        os.rename(temporary, link)
        sync_directory(link.parent)
    except BaseException:
        os.rename(saved_link, link)
        raise
    # This removes only the superseded symlink, never either copy of the data.
    if not saved_link.is_symlink():
        raise ValueError('Unexpected saved link type; no deletion attempted')
    saved_link.unlink()
    sync_directory(link.parent)
    result.update(status='passed', destination=str(link), both_copies_retained=True)
    atomic_json(audit / (link.name + '.restore.json'), result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--destination', type=Path, required=True)
    parser.add_argument('--mount', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--original-audit', type=Path, required=True)
    parser.add_argument('--audit', type=Path, required=True)
    args = parser.parse_args()
    source, destination, mount = args.source.resolve(), args.destination.resolve(), args.mount.resolve()
    if not os.path.ismount(mount) or mount not in destination.parents:
        raise ValueError('Backup filesystem must already be mounted')
    if source.stat().st_dev == mount.stat().st_dev:
        raise ValueError('Backup must be on a different filesystem')
    config = json.loads(args.config.read_text())
    keys = ['spacemouse']
    for spec in config['cameras'].values():
        value = os.environ.get(spec['serial_env'])
        if not value:
            raise ValueError('Missing ' + spec['serial_env'])
        keys.append(value)
    with ExitStack() as stack:
        for key in sorted(set(keys)):
            token = hashlib.sha256(key.encode()).hexdigest()[:24]
            handle = stack.enter_context((Path('/tmp') / ('luoshi-capture-' + token + '.lock')).open('a+'))
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            handle.seek(0)
            handle.truncate()
            handle.write(str(os.getpid()))
            handle.flush()
        plan = json.loads((args.original_audit / 'plan.json').read_text())
        if str(source) != plan['source'] or str(destination) != plan['destination']:
            raise ValueError('Backup paths differ from migration record')
        links = [source / name for name in plan['runs'] if (source / name).is_symlink()]
        needed = sum(sum(row[3] for row in snapshot(link.resolve()).values()) for link in links)
        if shutil.disk_usage(source).free < needed + 2 * 2**30:
            raise ValueError('Not enough SSD space to restore all originals plus 2 GiB; nothing removed')
        args.audit.mkdir(parents=True, exist_ok=True)
        atomic_json(args.audit / 'plan.json', dict(source=str(source), destination=str(destination),
            restore=[p.name for p in links], runs=plan['runs'], mode='copy_only_keep_both'))
        progress = dict(status='running', phase='restore_ssd', restored=0,
            restore_total=len(links), backed_up=0, total=len(plan['runs']),
            data_deletion_enabled=False)
        atomic_json(args.audit / 'progress.json', progress)
        restored = set()
        try:
            for link in links:
                result = restore_link(link, destination / link.name, args.audit, args.original_audit)
                restored.add(link.name)
                progress.update(restored=len(restored), backed_up=len(restored), last_run=link.name)
                atomic_json(args.audit / 'progress.json', progress)
                print(json.dumps(progress), flush=True)
            progress['phase'] = 'backup_remaining'
            atomic_json(args.audit / 'progress.json', progress)
            for name in plan['runs']:
                if name in restored:
                    continue
                run = source / name
                if run.is_symlink() or not run.is_dir():
                    raise ValueError('Expected real SSD source: ' + str(run))
                before = snapshot(run)
                if shutil.disk_usage(mount).free < sum(v[0] for v in before.values()) + 2 * 2**30:
                    raise ValueError('Backup disk reserve insufficient; originals retained')
                result = copy_tree_verified(run, destination / name, args.audit / (name + '.backup.sha256.jsonl'))
                result.update(status='passed', both_copies_retained=True)
                atomic_json(args.audit / (name + '.backup.json'), result)
                progress.update(backed_up=progress['backed_up'] + 1, last_run=name)
                atomic_json(args.audit / 'progress.json', progress)
                print(json.dumps(progress), flush=True)
            progress.update(status='passed', phase='complete',
                all_ssd_originals_are_real_directories=all(
                    (source / name).is_dir() and not (source / name).is_symlink() for name in plan['runs']))
        except BaseException as exc:
            progress.update(status='interrupted', error=f'{type(exc).__name__}: {exc}')
            raise
        finally:
            atomic_json(args.audit / 'progress.json', progress)


if __name__ == '__main__':
    main()
