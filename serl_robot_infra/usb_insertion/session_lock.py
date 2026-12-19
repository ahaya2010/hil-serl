"""Keep one recorder in this deployment in charge of the shared devices."""

from contextlib import contextmanager
import fcntl
import os
from pathlib import Path


@contextmanager
def hardware_session(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Never unlink a lock file: another process may already have opened its inode.
    with path.open('a+') as stream:
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            stream.seek(0)
            owner = stream.read().strip()
            owner = owner if owner.isdecimal() else 'unknown'
            raise RuntimeError(
                f'已有采集/自检进程占用设备（PID {owner}）。请在原终端正常结束并等待退出，再启动。'
            ) from None
        stream.seek(0)
        stream.truncate()
        stream.write(str(os.getpid()) + '\n')
        stream.flush()
        try:
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
