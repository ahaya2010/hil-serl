"""Optional, detached success-episode uploads. This module never opens hardware."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys


SSH = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
       '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=3',
       '-o', 'StrictHostKeyChecking=yes']


def add_upload_arguments(parser):
    route = parser.add_mutually_exclusive_group()
    route.add_argument('--upload-ssh', dest='upload_transport', action='store_const', const='ssh',
                       help='Upload success folders via the LAN SSH destination (LUOSHI_UPLOAD_SSH_HOST)')
    route.add_argument('--upload-ethernet', dest='upload_transport', action='store_const', const='ethernet',
                       help='Upload success folders via the direct cable destination (LUOSHI_UPLOAD_ETHERNET_HOST)')
    parser.add_argument('--upload-success', action=argparse.BooleanOptionalAction, default=None,
                        help='Legacy upload switch using LUOSHI_UPLOAD_HOST; default disabled')
    parser.add_argument('--upload-host',
                        help='Explicit user@host override for the selected upload destination')
    parser.add_argument('--upload-root', default=os.environ.get('LUOSHI_UPLOAD_ROOT'),
                        help='Absolute remote parent directory; defaults to LUOSHI_UPLOAD_ROOT')


def validate_destination(host, root):
    if not host or not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.-]*@[A-Za-z0-9][A-Za-z0-9.-]*', host):
        raise ValueError('upload-host must be user@host')
    if (not root or not re.fullmatch(r'/[A-Za-z0-9_./-]+', root)
            or '..' in Path(root).parts or root == '/'):
        raise ValueError('upload-root must be an absolute, non-root remote directory without ..')


def validate_upload_arguments(parser, args):
    transport = getattr(args, 'upload_transport', None)
    if transport:
        if args.upload_success is False:
            parser.error('--no-upload-success cannot be combined with an upload route')
        args.upload_success = True
    if hasattr(args, 'upload_success'):
        args.upload_success = bool(args.upload_success)
    if getattr(args, 'upload_success', False):
        variable = {'ssh': 'LUOSHI_UPLOAD_SSH_HOST',
                    'ethernet': 'LUOSHI_UPLOAD_ETHERNET_HOST'}.get(transport, 'LUOSHI_UPLOAD_HOST')
        args.upload_host = args.upload_host or os.environ.get(variable)
        if not args.upload_host:
            parser.error(f'Set {variable} or provide --upload-host')
        try:
            validate_destination(args.upload_host, args.upload_root)
        except ValueError as exc:
            parser.error(str(exc))


def eligible(run):
    run = Path(run)
    report = json.loads((run / 'report.json').read_text())
    if (report.get('status') != 'passed' or report.get('outcome') != 'success'
            or report.get('export_committed') is not True
            or report.get('purpose', 'task') != 'task'):
        return False
    if report.get('persistent_capture'):
        persistence = run / 'persistence.json'
        if not persistence.exists() or json.loads(persistence.read_text()).get('status') != 'passed':
            return False
    session_file = run / 'session.json'
    session = json.loads(session_file.read_text()) if session_file.exists() else {}
    compression = run / 'storage' / 'compression-latest.json'
    if session.get('raw_storage', {}).get('post_run_compression_requested') or compression.exists():
        if not compression.exists() or json.loads(compression.read_text()).get('status') != 'passed':
            return False
    reset = run / 'post-trial-reset.json'
    if reset.exists() and json.loads(reset.read_text()).get('status') in (
            'recording', 'awaiting_confirmation', 'resetting'):
        return False
    return True


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def enqueue(run, host, root):
    validate_destination(host, root)
    run = Path(run).resolve()
    if not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.-]*', run.name):
        raise ValueError('Unsafe episode directory name')
    if not eligible(run):
        raise ValueError('Episode is not a finalized, committed success')
    key = hashlib.sha256(f'{run}\n{host}\n{root}'.encode()).hexdigest()[:16]
    job = run.parent / 'transfers' / f'{run.name}-{key}'
    job.mkdir(parents=True, exist_ok=True)
    with (job / 'enqueue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with (job / 'worker.lock').open('a') as worker_lock:
            try:
                fcntl.flock(worker_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return job  # Already queued/running in a detached worker.
            request = dict(run=str(run), host=host, root=root)
            write_json(job / 'request.json', request)
            write_json(job / 'status.json', dict(request, status='queued'))
        with (job / 'worker.log').open('ab') as log:
            subprocess.Popen([sys.executable, '-B', str(Path(__file__).resolve()), '--job', str(job)],
                             stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                             start_new_session=True, close_fds=True)
    return job


def maybe_enqueue(args):
    """Network/queue failures must never change robot reset or collection behavior."""
    if not getattr(args, 'upload_success', False) or getattr(args, 'purpose', 'task') == 'reset':
        return
    try:
        if eligible(args.output):
            job = enqueue(args.output, args.upload_host, args.upload_root)
            print(f'成功回合已排队后台上传；状态及重试记录：{job}', flush=True)
    except Exception as exc:
        print(f'上传排队失败（本地回合保留，采集流程继续）：{exc}', flush=True)


def inventory(run, *, hashes):
    files = {}
    for path in sorted(run.rglob('*')):
        if path.is_symlink():
            raise ValueError(f'Symlinks are not supported: {path}')
        if path.is_dir():
            continue
        if not path.is_file():
            raise ValueError(f'Not a regular file: {path}')
        before = path.stat()
        row = dict(size=before.st_size, mtime_ns=before.st_mtime_ns)
        if hashes:
            digest = hashlib.sha256()
            with path.open('rb') as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                    digest.update(chunk)
            row['sha256'] = digest.hexdigest()
        after = path.stat()
        if (before.st_ino, before.st_size, before.st_mtime_ns) != (
                after.st_ino, after.st_size, after.st_mtime_ns):
            raise RuntimeError(f'Source changed: {path}')
        files[path.relative_to(run).as_posix()] = row
    return files


# Passed as a single quoted python argument over SSH; file names are JSON input.
REMOTE_VERIFY = '''
import hashlib, json, pathlib, sys
manifest = json.load(sys.stdin)
stage, final = map(pathlib.Path, sys.argv[1:3])
def verify(root):
    files = {}
    if root.is_symlink():
        raise RuntimeError('Destination is a symlink')
    for p in root.rglob('*'):
        if p.is_symlink():
            raise RuntimeError('Destination contains a symlink')
        if p.is_file():
            files[p.relative_to(root).as_posix()] = p
    if set(files) != set(manifest):
        raise RuntimeError('File list mismatch: ' + str(root))
    for name, row in manifest.items():
        p = files[name]
        h = hashlib.sha256()
        with p.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1048576), b''):
                h.update(chunk)
        if p.stat().st_size != row['size'] or h.hexdigest() != row['sha256']:
            raise RuntimeError('SHA256/size mismatch: ' + name)
if '--existing' in sys.argv[3:]:
    if not final.exists() and not final.is_symlink():
        sys.exit(3)
    verify(final)
    print(json.dumps(dict(status='already_verified', files=len(manifest))))
    sys.exit(0)
verify(stage)
if final.exists() or final.is_symlink():
    verify(final)  # Never overwrite a conflicting finalized episode.
else:
    stage.rename(final)
print(json.dumps(dict(status='verified', files=len(manifest))))
'''


def transfer(job):
    """Serialized rsync, SHA256 verification, then publish the episode directory."""
    job = Path(job).resolve()
    with (job / 'worker.lock').open('a') as own_lock:
        try:
            fcntl.flock(own_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return 0
        request = json.loads((job / 'request.json').read_text())
        run, host, root = Path(request['run']), request['host'], request['root']
        validate_destination(host, root)
        status = dict(request, status='queued', updated_at=datetime.now(timezone.utc).isoformat())
        write_json(job / 'status.json', status)
        # One sender per data root limits disk/network contention during collection.
        with (job.parent / 'sender.lock').open('a') as sender:
            fcntl.flock(sender, fcntl.LOCK_EX)
            try:
                status.update(status='running', updated_at=datetime.now(timezone.utc).isoformat())
                write_json(job / 'status.json', status)
                if not eligible(run):
                    raise ValueError('Episode no longer eligible')
                manifest = inventory(run, hashes=True)
                if not manifest:
                    raise ValueError('Empty episode')
                write_json(job / 'manifest.json', manifest)
                stage = f'{root.rstrip("/")}/.uploading/{run.name}'
                final = f'{root.rstrip("/")}/{run.name}'
                probe = shlex.join(['python3', '-c', REMOTE_VERIFY, stage, final, '--existing'])
                existing = subprocess.run(SSH + [host, probe], input=json.dumps(manifest),
                                          text=True, timeout=3600)
                if existing.returncode not in (0, 3):
                    raise RuntimeError(f'Remote check failed ({existing.returncode}); see worker.log')
                if existing.returncode == 3:
                    subprocess.run(SSH + [host, 'mkdir -p -- ' + shlex.quote(stage)],
                                   check=True, timeout=30)
                    subprocess.run(['rsync', '-rt', '--checksum', '--partial', '--protect-args',
                                    '--timeout=120', '--info=progress2', '-e', shlex.join(SSH),
                                    str(run) + '/', f'{host}:{stage}/'], check=True)
                expected = {name: {k: v for k, v in row.items() if k != 'sha256'}
                            for name, row in manifest.items()}
                if inventory(run, hashes=False) != expected or not eligible(run):
                    raise RuntimeError('Source changed during transfer; retry after it is finalized')
                if existing.returncode == 3:
                    command = shlex.join(['python3', '-c', REMOTE_VERIFY, stage, final])
                    subprocess.run(SSH + [host, command], input=json.dumps(manifest), text=True,
                                   check=True, timeout=3600)
                status.update(status='passed', remote_directory=final, files=len(manifest),
                              bytes=sum(row['size'] for row in manifest.values()),
                              verification='sha256_each_file')
                return 0
            except Exception as exc:
                status.update(status='failed', error=f'{type(exc).__name__}: {exc}')
                print(status['error'], flush=True)
                return 1
            finally:
                status['updated_at'] = datetime.now(timezone.utc).isoformat()
                write_json(job / 'status.json', status)


if __name__ == '__main__':
    os.nice(10)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', required=True, type=Path)
    raise SystemExit(transfer(parser.parse_args().job))
