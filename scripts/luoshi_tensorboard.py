#!/usr/bin/env python3
"""Serve live TensorBoard curves, backfilling existing SAC/BC JSON metrics."""
import argparse
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'serl_robot_infra'))
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--logdir', type=Path, required=True)
    parser.add_argument('--port', type=int, default=6006)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    os.nice(10)
    args.logdir.mkdir(parents=True, exist_ok=True)
    with (args.logdir / 'bridge.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        from luoshi_env.tensorboard_logs import LogBridge
        bridge = LogBridge(args.source, args.logdir)
        server = None
        stopping = False
        def stop(*_):
            nonlocal stopping
            stopping = True
        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        def start_server():
            return subprocess.Popen([sys.executable, '-m', 'tensorboard.main',
                '--logdir', str(args.logdir.resolve()), '--host', '127.0.0.1', '--port', str(args.port),
                '--load_fast=false'])
        try:
            bridge.poll()
            if args.once:
                return
            server = start_server()
            print(f'TensorBoard: http://127.0.0.1:{args.port}/', flush=True)
            while not stopping:
                if server.poll() is not None:
                    raise RuntimeError('TensorBoard exited; check port and log')
                if bridge.poll():
                    # Late/corrected assessments rebuild their event stream.
                    # Drop TensorBoard's old in-memory points as well.
                    server.terminate()
                    server.wait(timeout=10)
                    server = start_server()
                for _ in range(50):
                    if stopping:
                        break
                    time.sleep(.1)
        finally:
            bridge.close()
            if server is not None and server.poll() is None:
                server.terminate()
                server.wait(timeout=10)


if __name__ == '__main__':
    main()
