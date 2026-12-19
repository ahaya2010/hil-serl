#!/usr/bin/env python3
"""Launch one audited offline experiment after its predecessor completes."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


def prerequisite_state(parent):
    path = Path(parent)/'process-result.json'
    if not path.exists():
        return 'waiting'
    result = json.loads(path.read_text())
    if result.get('status') != 'completed' or result.get('exit_code') != 0:
        return 'blocked_predecessor_failed'
    progress = json.loads((Path(parent)/'training/progress.json').read_text())
    return ('ready' if progress['status'] == 'completed' and progress['step'] == progress['target']
            else 'blocked_predecessor_incomplete')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    root, output = Path(plan['cwd']), args.plan.resolve().parent
    def status(state, **extra):
        value = dict(status=state, updated_at=datetime.now(timezone.utc).isoformat(),
                     predecessor=plan['predecessor'], **extra)
        temporary = output/'queue-status.tmp'
        temporary.write_text(json.dumps(value, indent=2)+'\n')
        temporary.replace(output/'queue-status.json')
    with (output/'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (output/'training').exists():
            raise FileExistsError('Refuse to launch twice or silently resume')
        while True:
            state = prerequisite_state(plan['predecessor'])
            status(state)
            if state != 'waiting':
                break
            time.sleep(20)
        if state != 'ready':
            return
        for path, expected in plan['pinned_sha256'].items():
            if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
                status('blocked_input_changed', path=path)
                return
        with (output/'train.log').open('xb') as stream:
            process = subprocess.Popen(plan['command'], cwd=root, stdin=subprocess.DEVNULL,
                stdout=stream, stderr=subprocess.STDOUT,
                env=dict(os.environ, XLA_PYTHON_CLIENT_PREALLOCATE='false', MPLBACKEND='Agg'))
            status('training', pid=process.pid)
            code = process.wait()
            if code == 0:
                code = subprocess.call(plan['summary_command'], cwd=root,
                    stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
        status('completed' if code == 0 else 'failed', exit_code=code)
        (output/'process-result.json').write_text(json.dumps(dict(
            status='completed' if code == 0 else 'failed', exit_code=code))+'\n')


if __name__ == '__main__':
    main()
