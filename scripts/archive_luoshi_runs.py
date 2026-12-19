#!/usr/bin/env python3
"""Copy completed runs, verify SHA256, then replace SSD directories with links.

Run only while collection is stopped. No image conversion or replay edits.
The destination must be on the explicitly named mounted filesystem.
"""
import argparse
from contextlib import ExitStack
import ctypes
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import time


def atomic_json(path, value):
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    sync_directory(path.parent)


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def sync_filesystem(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.syncfs(fd) != 0:
            raise OSError(ctypes.get_errno(), 'syncfs failed')
    finally:
        os.close(fd)


def snapshot(root):
    result = {}
    for base, directories, files in os.walk(root):
        for name in directories:
            if (Path(base) / name).is_symlink():
                raise ValueError('Nested directory symlink: ' + str(Path(base) / name))
        for name in files:
            path = Path(base) / name
            entry = path.lstat()
            if not stat.S_ISREG(entry.st_mode):
                raise ValueError('Non-regular file: ' + str(path))
            result[str(path.relative_to(root))] = (
                entry.st_size, entry.st_mtime_ns, entry.st_ino, entry.st_blocks * 512)
    return result


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def copy_verified(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if destination.is_symlink() or not destination.is_file():
            raise ValueError('Unexpected destination: ' + str(destination))
        digest = sha256(source)
        if source.stat().st_size != destination.stat().st_size or sha256(destination) != digest:
            raise ValueError('Existing destination differs; original retained: ' + str(destination))
        return digest
    temporary = destination.with_name(destination.name + '.copying')
    if temporary.is_symlink():
        raise ValueError('Unexpected temporary symlink')
    digest = hashlib.sha256()
    with source.open('rb') as reader, temporary.open('wb') as writer:
        for block in iter(lambda: reader.read(4 * 1024 * 1024), b''):
            writer.write(block)
            digest.update(block)
    if sha256(temporary) != digest.hexdigest():
        raise ValueError('Copy SHA256 mismatch: ' + str(source))
    shutil.copystat(source, temporary)
    os.replace(temporary, destination)
    return digest.hexdigest()


def archive_run(source, destination, audit, expected=None):
    before = snapshot(source)
    if expected is not None and set(before) != set(expected):
        raise ValueError('Source inventory differs from accepted backup; original retained')
    backup = source.with_name('.' + source.name + '.archive-original')
    link = source.with_name('.' + source.name + '.archive-link')
    if backup.exists() or backup.is_symlink() or link.exists() or link.is_symlink():
        raise ValueError('Interrupted switch requires inspection: ' + str(source))
    destination.mkdir(parents=True, exist_ok=True)
    if destination.is_symlink():
        raise ValueError('Destination must be a real directory')
    existing = snapshot(destination)
    if expected is not None and set(existing) != set(expected):
        raise ValueError('Backup inventory differs from accepted backup; original retained')
    if set(existing) - set(before):
        raise ValueError('Unexpected extra destination files; original retained')
    manifest = audit / (source.name + '.sha256.jsonl')
    started = last = time.monotonic()
    copied = 0
    with manifest.open('w') as stream:
        for number, (relative, info) in enumerate(sorted(before.items()), 1):
            digest = copy_verified(source / relative, destination / relative)
            if expected is not None and (
                    digest != expected[relative]['sha256'] or info[0] != expected[relative]['bytes']):
                raise ValueError('Content differs from accepted backup SHA256; original retained')
            copied += info[0]
            stream.write(json.dumps(dict(path=relative, bytes=info[0], sha256=digest)) + '\n')
            if time.monotonic() - last >= 30:
                print(json.dumps(dict(phase='copy_verified', run=source.name,
                    files=number, total_files=len(before), gib=round(copied / 2**30, 2))), flush=True)
                last = time.monotonic()
        stream.flush()
        os.fsync(stream.fileno())
    # Preserve even empty directories and their metadata.
    for base, directories, _ in os.walk(source, topdown=False):
        relative = Path(base).relative_to(source)
        (destination / relative).mkdir(parents=True, exist_ok=True)
        shutil.copystat(base, destination / relative)
    if snapshot(source) != before:
        raise ValueError('Source changed during migration; original retained')
    after = snapshot(destination)
    if set(after) != set(before) or any(after[k][:2] != before[k][:2] for k in before):
        raise ValueError('Destination inventory mismatch; original retained')
    # All destination data and hash evidence must be durable before SSD release.
    sync_filesystem(destination)
    receipt = dict(status='verified_before_switch', source=str(source),
        destination=str(destination), files=len(before), bytes=copied,
        source_allocated_bytes=sum(v[3] for v in before.values()),
        manifest=str(manifest), manifest_sha256=sha256(manifest))
    receipt_path = audit / (source.name + '.json')
    atomic_json(receipt_path, receipt)
    link.symlink_to(destination, target_is_directory=True)
    os.rename(source, backup)
    try:
        os.replace(link, source)
        sync_directory(source.parent)
    except BaseException:
        os.rename(backup, source)
        link.unlink(missing_ok=True)
        raise
    if not source.is_symlink() or source.resolve() != destination.resolve():
        raise RuntimeError('Link verification failed; SSD backup retained')
    receipt['status'] = 'linked_original_retained'
    atomic_json(receipt_path, receipt)
    shutil.rmtree(backup)
    sync_directory(source.parent)
    receipt.update(status='passed', elapsed_s=time.monotonic() - started)
    atomic_json(receipt_path, receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--destination', type=Path, required=True)
    parser.add_argument('--mount', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--audit', type=Path, required=True)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--release-source', action='store_true',
                        help='Explicitly permit removing verified SSD copies; omit for no deletion')
    parser.add_argument('--backup-audit', type=Path,
                        help='Passed copy-only backup; restrict release to its original inventory')
    args = parser.parse_args()
    if args.execute and not args.release_source:
        parser.error('SSD release is disabled by default. For copy-only use backup_luoshi_runs.py.')
    source, destination, mount = args.source.resolve(), args.destination.absolute(), args.mount.resolve()
    if not os.path.ismount(mount) or mount not in destination.parents:
        raise ValueError('Destination must be below an existing mount')
    if source.stat().st_dev == mount.stat().st_dev:
        raise ValueError('Source and destination must be on different filesystems')
    if destination.exists() and (destination.is_symlink() or destination.resolve() != destination):
        raise ValueError('Destination path must not contain symlinks')
    config = json.loads(args.config.read_text())
    accepted = None
    if args.backup_audit:
        acceptance = json.loads((args.backup_audit / 'acceptance.json').read_text())
        backup_plan = json.loads((args.backup_audit / 'plan.json').read_text())
        if (acceptance.get('status') != 'passed' or acceptance.get('mode') != 'copy_only_keep_both'
                or backup_plan['source'] != str(source) or backup_plan['destination'] != str(destination)):
            raise ValueError('Backup acceptance or paths differ')
        accepted = {}
        for name in backup_plan['runs']:
            receipt_path = args.backup_audit / (name + '.restore.json')
            if not receipt_path.exists():
                receipt_path = args.backup_audit / (name + '.backup.json')
            receipt = json.loads(receipt_path.read_text())
            manifest = Path(receipt['manifest'])
            if (receipt.get('status') != 'passed' or not receipt.get('both_copies_retained')
                    or sha256(manifest) != receipt['manifest_sha256']):
                raise ValueError('Invalid accepted backup evidence: ' + name)
            accepted[name] = manifest
    keys = ['spacemouse']
    for spec in config['cameras'].values():
        serial = os.environ.get(spec['serial_env'])
        if not serial:
            raise ValueError('Missing environment: ' + spec['serial_env'])
        keys.append(serial)
    with ExitStack() as stack:
        for key in sorted(set(keys)):
            token = hashlib.sha256(key.encode()).hexdigest()[:24]
            handle = stack.enter_context((Path('/tmp') / ('luoshi-capture-' + token + '.lock')).open('a+'))
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            handle.seek(0)
            handle.truncate()
            handle.write(str(os.getpid()))
            handle.flush()
        runs = []
        skipped = []
        for path in sorted(source.iterdir()):
            if path.is_symlink() or not path.is_dir() or not path.name.startswith(('demo-', 'online-')):
                continue
            if accepted is not None and path.name not in accepted:
                skipped.append(path.name)
                continue
            if '-verify-' in path.name or not (path / 'report.json').is_file():
                skipped.append(path.name)
                continue
            report = json.loads((path / 'report.json').read_text())
            if report.get('status') not in ('passed', 'failed'):
                skipped.append(path.name)
                continue
            runs.append(path)
        # Oldest first: preserve more recent runs on SSD until their own turn.
        planned = sum(sum(info[0] for info in snapshot(p).values()) for p in runs)
        if accepted is None and shutil.disk_usage(mount).free < planned + 10 * 2**30:
            raise ValueError('Destination has insufficient space plus 10 GiB reserve')
        plan = dict(source=str(source), destination=str(destination), runs=[p.name for p in runs],
                    skipped=skipped, bytes=planned, execute=args.execute,
                    backup_audit=None if args.backup_audit is None else str(args.backup_audit),
                    release_source=args.release_source)
        print(json.dumps(dict(runs=len(runs), gib=round(planned / 2**30, 2), execute=args.execute)), flush=True)
        if not args.execute:
            return
        audit = args.audit.absolute()
        audit.mkdir(parents=True, exist_ok=True)
        atomic_json(audit / 'plan.json', plan)
        progress = dict(status='running', completed=0, total=len(runs),
                        verified_bytes=0, released_allocated_bytes=0,
                        source_free_before=shutil.disk_usage(source).free)
        atomic_json(audit / 'progress.json', progress)
        try:
            for run in runs:
                if not os.path.ismount(mount) or mount.stat().st_dev == source.stat().st_dev:
                    raise RuntimeError('Archive mount unavailable')
                expected = None if accepted is None else {
                    row['path']: row for row in map(json.loads, accepted[run.name].read_text().splitlines())}
                receipt = archive_run(run, destination / run.name, audit, expected)
                progress['completed'] += 1
                progress['verified_bytes'] += receipt['bytes']
                progress['released_allocated_bytes'] += receipt['source_allocated_bytes']
                progress['last_run'] = run.name
                progress['source_free_now'] = shutil.disk_usage(source).free
                atomic_json(audit / 'progress.json', progress)
                print(json.dumps(progress), flush=True)
            progress['status'] = 'passed'
        except BaseException as exc:
            progress.update(status='interrupted', error=f'{type(exc).__name__}: {exc}')
            raise
        finally:
            atomic_json(audit / 'progress.json', progress)


if __name__ == '__main__':
    main()
