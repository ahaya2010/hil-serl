"""Offline, byte-preserving NPZ repacking for camera frames only."""
import hashlib
import json
import os
from pathlib import Path
import time
import uuid
import zipfile

from usb_insertion.recording import atomic_json, _sync_directory


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def repack_frame(path, journal):
    """Verify every decompressed NPY byte before atomic replacement.

    Never called during acquisition. Episode steps and replay hashes are untouched.
    A durable intent maps old/new container hashes even if interrupted after replace.
    """
    path = Path(path)
    if path.is_symlink() or not path.name.startswith('frame-') or path.suffix != '.npz':
        raise ValueError('Only regular camera frame NPZ files may be repacked')
    initial = path.stat()
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.compressing')
    try:
        with zipfile.ZipFile(path) as source:
            members = source.infolist()
            if not members or len({m.filename for m in members}) != len(members):
                raise ValueError('Empty or duplicate NPZ members')
            if all(m.compress_type == zipfile.ZIP_DEFLATED for m in members):
                return dict(status='already_compressed', saved_bytes=0)
            expected = {}
            with zipfile.ZipFile(temporary, 'x', compression=zipfile.ZIP_DEFLATED,
                                 compresslevel=1, allowZip64=True) as target:
                for member in members:
                    if not member.filename.endswith('.npy'):
                        raise ValueError('Unexpected non-NPY member')
                    data = source.read(member)  # Also validates original CRC.
                    expected[member.filename] = hashlib.sha256(data).hexdigest()
                    target.writestr(member.filename, data)
        with zipfile.ZipFile(temporary) as packed:
            if set(packed.namelist()) != set(expected):
                raise ValueError('Repacked member names differ')
            for name, digest in expected.items():
                if hashlib.sha256(packed.read(name)).hexdigest() != digest:
                    raise ValueError('Repacked NPY bytes differ: '+name)
        size = temporary.stat().st_size
        if size >= initial.st_size:
            return dict(status='not_smaller', saved_bytes=0)
        current = path.stat()
        if (current.st_ino, current.st_mtime_ns, current.st_size) != (
                initial.st_ino, initial.st_mtime_ns, initial.st_size):
            raise RuntimeError('Source changed during compression')
        os.chmod(temporary, initial.st_mode & 0o777)
        with temporary.open('rb') as stream:
            os.fsync(stream.fileno())
        record = dict(path=str(path.resolve()), before_bytes=initial.st_size, after_bytes=size,
                      before_sha256=file_digest(path), after_sha256=file_digest(temporary),
                      npy_member_sha256=expected)
        journal.write(json.dumps(dict(record, phase='verified_before_replace'))+'\n')
        journal.flush()
        os.fsync(journal.fileno())
        os.replace(temporary, path)
        _sync_directory(path.parent)
        journal.write(json.dumps(dict(path=record['path'], phase='replaced',
                                      after_sha256=record['after_sha256']))+'\n')
        journal.flush()
        os.fsync(journal.fileno())
        return dict(status='compressed', saved_bytes=initial.st_size-size)
    finally:
        temporary.unlink(missing_ok=True)


def compress_run(run):
    """Repack raw camera directories; caller owns deployment/maintenance locks."""
    run = Path(run).resolve()
    if not (run/'report.json').is_file():
        raise ValueError('Only finished runs with report.json may be compressed')
    directories = sorted(p for p in run.iterdir() if p.is_dir() and not p.is_symlink()
                         and (p/'frames.jsonl').is_file())
    output = run/'storage'
    output.mkdir(exist_ok=True)
    report = dict(run=str(run), status='running', files=0, compressed=0, saved_bytes=0,
                  format='NPZ DEFLATE level 1; NPY member bytes unchanged',
                  episode_and_replay_modified=False)
    started = last_update = time.monotonic()
    try:
        with (output/'lossless-repack.jsonl').open('a') as journal:
            for directory in directories:
                for path in sorted(directory.glob('frame-*.npz')):
                    result = repack_frame(path, journal)
                    report['files'] += 1
                    report['compressed'] += result['status'] == 'compressed'
                    report['saved_bytes'] += result['saved_bytes']
                    if time.monotonic()-last_update > 10:
                        atomic_json(output/'compression-latest.json', report)
                        print(f'{run.name}: {report["files"]} frames, '
                              f'saved {report["saved_bytes"]/2**30:.2f} GiB', flush=True)
                        last_update = time.monotonic()
        report['status'] = 'passed'
    except BaseException as exc:
        report.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                      error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        report['elapsed_s'] = time.monotonic()-started
        atomic_json(output/'compression-latest.json', report)
    print(json.dumps(report), flush=True)
    return report
