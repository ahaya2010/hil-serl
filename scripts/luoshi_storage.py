#!/usr/bin/env python3
"""Losslessly compact finished camera runs while acquisition is stopped."""
import argparse
from contextlib import ExitStack
import hashlib
import os
from pathlib import Path

from luoshi_env.session_config import load
from luoshi_env.storage import compress_run
from usb_insertion.session_lock import hardware_session


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--run', type=Path, action='append', default=[])
    parser.add_argument('--data-root', type=Path, help='All finished demo/online runs directly under this root')
    args = parser.parse_args()
    config = load(args.config)
    runs = list(args.run)
    if args.data_root:
        runs.extend(p for p in sorted(args.data_root.iterdir()) if p.is_dir()
                    and p.name.startswith(('demo-', 'online-')) and (p/'report.json').is_file())
    if not runs:
        parser.error('Provide --run or --data-root')
    keys = ['spacemouse']
    for spec in config['cameras'].values():
        serial = os.environ.get(spec['serial_env'])
        if not serial:
            parser.error('Set '+spec['serial_env'])
        keys.append(serial)
    with ExitStack() as locks:
        # Same lock order as recording; no device APIs or robot connection.
        for key in sorted(set(keys)):
            token = hashlib.sha256(key.encode()).hexdigest()[:24]
            locks.enter_context(hardware_session(Path('/tmp')/('luoshi-capture-'+token+'.lock')))
        for run in dict.fromkeys(p.resolve() for p in runs):
            compress_run(run)


if __name__ == '__main__':
    main()
