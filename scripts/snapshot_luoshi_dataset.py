#!/usr/bin/env python3
"""Verified dataset snapshot, then archive only completed raw run directories.

Replay, annotations and experiments keep their SSD copies. All regular files
are copied and SHA256 checked before any release. Internal links are translated
to relative archive links. Collection is blocked by its SpaceMouse lock; known
metadata writers are briefly paused only during the final snapshot reconciliation.
"""
import argparse
from contextlib import ExitStack, contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import stat
import subprocess
import time

from archive_luoshi_runs import atomic_json, sha256, sync_directory, sync_filesystem


def inventory(root):
    result = {}
    for base, dirs, files in os.walk(root, followlinks=False):
        for name in dirs + files:
            p = Path(base) / name
            try:
                s = p.lstat()
            except FileNotFoundError:
                continue  # Atomic writer rename; final reconciliation rechecks it.
            rel = str(p.relative_to(root))
            if stat.S_ISLNK(s.st_mode):
                target = p.resolve(strict=True)
                target.relative_to(root)  # No unbacked external dependencies.
                result[rel] = dict(kind='link', target=str(target.relative_to(root)))
            elif stat.S_ISREG(s.st_mode):
                result[rel] = dict(kind='file', size=s.st_size, mtime=s.st_mtime_ns,
                                   inode=s.st_ino, blocks=s.st_blocks * 512)
            elif stat.S_ISDIR(s.st_mode):
                result[rel] = dict(kind='dir')
            else:
                raise ValueError('Unsupported entry: ' + str(p))
    return result


def copy_entry(source, destination, rel, info):
    src, dst = source / rel, destination / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    if info['kind'] == 'dir':
        dst.mkdir(exist_ok=True)
        return dict(info)
    if info['kind'] == 'link':
        target = os.path.relpath(destination / info['target'], dst.parent)
        if dst.is_symlink() and os.readlink(dst) == target:
            return dict(info)
        if dst.exists() or dst.is_symlink():
            raise ValueError('Unexpected link destination: ' + str(dst))
        dst.symlink_to(target)
        return dict(info)
    if dst.is_symlink():
        raise ValueError('Unexpected file symlink: ' + str(dst))
    temporary = dst.with_name(dst.name + '.snapshot-copying')
    if temporary.is_symlink():
        raise ValueError('Unexpected temporary symlink')
    digest = hashlib.sha256()
    with src.open('rb') as reader, temporary.open('wb') as writer:
        for block in iter(lambda: reader.read(4 * 1024 * 1024), b''):
            digest.update(block)
            writer.write(block)
    if sha256(temporary) != digest.hexdigest():
        raise ValueError('SHA256 mismatch: ' + rel)
    now = src.stat()
    if (now.st_size, now.st_mtime_ns, now.st_ino) != (info['size'], info['mtime'], info['inode']):
        temporary.unlink()
        raise ValueError('Source changed: ' + rel)
    shutil.copystat(src, temporary)
    os.replace(temporary, dst)
    return dict(info, sha256=digest.hexdigest())


@contextmanager
def pause_writers(pids, source):
    paused = []
    try:
        for pid in pids:
            proc = Path('/proc') / str(pid)
            cmd = (proc / 'cmdline').read_bytes().replace(b'\0', b' ').decode()
            allowed = ('luoshi_train_sac.py', 'luoshi_reward_annotate.py')
            if str(source) not in cmd or not any(name in cmd for name in allowed):
                raise ValueError('Not an expected v5 metadata writer: ' + str(pid))
            state = (proc / 'stat').read_text().split(') ')[1].split()[0]
            if state in ('T', 't'):
                raise ValueError('Writer was already stopped: ' + str(pid))
            os.kill(pid, signal.SIGSTOP)
            paused.append(pid)
        for pid in paused:
            for _ in range(100):
                if (Path('/proc') / str(pid) / 'stat').read_text().split(') ')[1].split()[0] in ('T', 't'):
                    break
                time.sleep(.01)
            else:
                raise RuntimeError('Writer did not pause')
        yield
    finally:
        for pid in paused:
            try:
                os.kill(pid, signal.SIGCONT)
            except ProcessLookupError:
                pass


def release_run(source, destination, relative, evidence, audit):
    src, dst = source / relative, destination / relative
    prefix = relative + '/'
    expected = {k[len(prefix):]: {a: b for a, b in v.items() if a != 'sha256'}
                for k, v in evidence.items() if k.startswith(prefix)}
    if any(v['kind'] == 'link' for v in expected.values()):
        raise ValueError('Raw run contains links: ' + relative)
    if inventory(src) != expected:
        raise ValueError('Run changed since verified snapshot: ' + relative)
    actual = inventory(dst)
    if set(actual) != set(expected) or any(
            actual[k]['kind'] != v['kind'] or (v['kind'] == 'file' and
            (actual[k]['size'], actual[k]['mtime']) != (v['size'], v['mtime']))
            for k, v in expected.items()):
        raise ValueError('Destination changed since verification: ' + relative)
    backup = src.with_name('.' + src.name + '.archive-original')
    link = src.with_name('.' + src.name + '.archive-link')
    if backup.exists() or backup.is_symlink() or link.exists() or link.is_symlink():
        raise ValueError('Interrupted switch requires inspection: ' + str(src))
    receipt = dict(source=str(src), destination=str(dst), status='verified_before_switch',
                   released_bytes=sum(v.get('blocks', 0) for v in expected.values()))
    receipt_path = audit / 'receipts' / (hashlib.sha256(relative.encode()).hexdigest() + '.json')
    atomic_json(receipt_path, receipt)
    link.symlink_to(dst, target_is_directory=True)
    os.rename(src, backup)
    try:
        os.replace(link, src)
        sync_directory(src.parent)
    except BaseException:
        os.rename(backup, src)
        link.unlink(missing_ok=True)
        raise
    if src.resolve() != dst or not src.is_symlink():
        raise RuntimeError('Link mismatch; SSD original retained')
    atomic_json(receipt_path, dict(receipt, status='linked_original_retained'))
    shutil.rmtree(backup)
    sync_directory(src.parent)
    receipt['status'] = 'passed'
    atomic_json(receipt_path, receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('source', 'destination', 'mount', 'audit'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--mount-uuid', required=True)
    parser.add_argument('--pause-pid', type=int, action='append', default=[])
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--release-source', action='store_true')
    args = parser.parse_args()
    source, dest, mount, audit = args.source.resolve(), args.destination.absolute(), args.mount.resolve(), args.audit.resolve()
    def check_mount():
        uuid = subprocess.check_output(['findmnt', '-n', '-o', 'UUID', '--target', str(mount)], text=True).strip()
        if not mount.is_mount() or uuid != args.mount_uuid or source.stat().st_dev == mount.stat().st_dev:
            raise ValueError('Archive filesystem identity differs')
    check_mount()
    if mount not in dest.parents or dest.exists() or dest.is_symlink():
        raise ValueError('Use a new destination below the verified mount')
    if source == audit or source in audit.parents:
        raise ValueError('Audit must be outside source')
    with ExitStack() as stack:
        token = hashlib.sha256(b'spacemouse').hexdigest()[:24]
        lock = stack.enter_context(open('/tmp/luoshi-capture-' + token + '.lock', 'a+'))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        before = inventory(source)
        total = sum(v.get('size', 0) for v in before.values())
        plan = dict(source=str(source), destination=str(dest), bytes=total, entries=len(before),
                    mode='full_snapshot_then_release_completed_raw_runs', pause_pids=args.pause_pid)
        print(json.dumps(plan), flush=True)
        if not args.execute:
            return
        if shutil.disk_usage(mount).free < total + 10 * 2**30:
            raise ValueError('Insufficient archive space')
        dest.mkdir(parents=True)
        audit.mkdir(parents=True, exist_ok=False)
        (audit / 'receipts').mkdir()
        lock.seek(0); lock.truncate(); lock.write(str(os.getpid())); lock.flush()
        atomic_json(audit / 'plan.json', plan)
        evidence = {}
        progress = dict(status='running', phase='copy_and_sha256', completed_files=0,
                        verified_bytes=0, total_bytes=total, released_bytes=0, released_runs=0,
                        source_free_before=shutil.disk_usage(source).free)
        def report():
            progress['updated_at'] = time.time()
            atomic_json(audit / 'progress.json', progress)
            print(json.dumps(progress), flush=True)
        report()
        try:
            last = time.monotonic()
            for rel, info in sorted(before.items()):
                try:
                    evidence[rel] = copy_entry(source, dest, rel, info)
                    progress['verified_bytes'] += info.get('size', 0)
                    progress['completed_files'] += info['kind'] == 'file'
                except (FileNotFoundError, ValueError) as exc:
                    if not (isinstance(exc, FileNotFoundError) or str(exc).startswith('Source changed:')):
                        raise
                if time.monotonic() - last >= 10:
                    check_mount(); report(); last = time.monotonic()
            progress['phase'] = 'final_reconciliation'; report()
            with pause_writers(args.pause_pid, source):
                final = inventory(source)
                # Remove only stale destination snapshot entries, never originals.
                for rel in sorted(set(inventory(dest)) - set(final), key=lambda k: (k.count('/'), k), reverse=True):
                    p = dest / rel
                    if p.is_dir() and not p.is_symlink():
                        p.rmdir()
                    else:
                        p.unlink()
                    evidence.pop(rel, None)
                for rel, info in sorted(final.items()):
                    old = {k: v for k, v in evidence.get(rel, {}).items() if k != 'sha256'}
                    if old != info:
                        evidence[rel] = copy_entry(source, dest, rel, info)
                if inventory(source) != final:
                    raise ValueError('Source changed during final reconciliation; no release')
                target = inventory(dest)
                if set(target) != set(final):
                    raise ValueError('Snapshot inventory mismatch')
                for rel, info in final.items():
                    got = target[rel]
                    if got['kind'] != info['kind'] or (info['kind'] == 'file' and
                            (got['size'], got['mtime']) != (info['size'], info['mtime'])) or (
                            info['kind'] == 'link' and got['target'] != info['target']):
                        raise ValueError('Snapshot entry mismatch: ' + rel)
                sync_filesystem(dest)
                atomic_json(audit / 'manifest.json', evidence)
                complete = dict(status='passed', files=sum(v['kind']=='file' for v in evidence.values()),
                                bytes=sum(v.get('size',0) for v in evidence.values()),
                                manifest_sha256=sha256(audit/'manifest.json'), snapshot_time=time.time())
                atomic_json(audit / 'backup-acceptance.json', complete)
            # Only complete raw run trees are archived. Live pools/models stay SSD.
            candidates = []
            for rel, info in evidence.items():
                if not rel.endswith('/report.json') or 'experiments' in Path(rel).parts:
                    continue
                run = str(Path(rel).parent)
                if run + '/episode' in evidence and evidence[run+'/episode']['kind']=='dir':
                    data=json.loads((source/rel).read_text())
                    if data.get('status') in ('passed','failed'):
                        candidates.append(run)
            atomic_json(audit/'release-plan.json', dict(runs=sorted(candidates), release=args.release_source))
            progress.update(phase='release_verified_raw_runs', total_runs=len(candidates),
                            verified_bytes=complete['bytes'], total_bytes=complete['bytes']); report()
            if args.release_source:
                for rel in sorted(candidates):
                    check_mount()
                    receipt=release_run(source,dest,rel,evidence,audit)
                    progress['released_bytes']+=receipt['released_bytes']
                    progress['released_runs']+=1
                    progress['last_run']=rel
                    report()
            progress.update(status='passed',phase='complete',source_free_after=shutil.disk_usage(source).free)
        except BaseException as exc:
            progress.update(status='failed',error=f'{type(exc).__name__}: {exc}')
            raise
        finally:
            report()


if __name__ == '__main__':
    main()
