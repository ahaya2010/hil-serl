#!/usr/bin/env python3
"""Unify already committed pools without rewriting episodes or duplicating images."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'serl_robot_infra'))
from luoshi_env.pool_import import import_pool
from usb_insertion.recording import atomic_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--destination', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Choose a new import report')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = import_pool(args.source, args.destination, execute=args.execute)
    atomic_json(args.output, report)
    print(json.dumps(dict(imported=len(report['imported']), planned=len(report['planned']),
                         unchanged=len(report['unchanged']), report=str(args.output)), indent=2))


if __name__ == '__main__':
    main()
