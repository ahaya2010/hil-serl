#!/usr/bin/env python3
"""Queue finalized success folders for a collection date, with durable audit logs."""
import argparse
from datetime import date, datetime
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'serl_robot_infra'))

from luoshi_env.episode_upload import (
    add_upload_arguments, eligible, enqueue, validate_upload_arguments, write_json,
)


def select_runs(root, day):
    runs = []
    for prefix in ('demo', 'online'):
        for run in root.glob(f'{prefix}-{day:%Y%m%d}-*'):
            if run.is_dir() and not run.is_symlink() and (run / 'report.json').is_file() and eligible(run):
                runs.append(run)
    return sorted(runs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', required=True, type=Path)
    parser.add_argument('--date', required=True, type=date.fromisoformat,
                        help='Collection date encoded in folder names, YYYY-MM-DD')
    add_upload_arguments(parser)
    parser.set_defaults(upload_success=True)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--wait', action='store_true', help='Wait for every background job and report failures')
    args = parser.parse_args()
    validate_upload_arguments(parser, args)
    if not args.upload_success:
        parser.error('This command uploads episodes; use --dry-run to only list them')
    root = args.data_root.resolve()
    runs = select_runs(root, args.date)
    plan = dict(date=str(args.date), host=args.upload_host, root=args.upload_root,
                transport=args.upload_transport or 'configured',
                runs=[str(run) for run in runs], count=len(runs))
    print(json.dumps(plan, indent=2), flush=True)
    if args.dry_run:
        return 0
    if not runs:
        parser.error('No finalized success episodes for this date')
    batch = root / 'transfers' / datetime.now().strftime('batch-%Y%m%d-%H%M%S-%f.json')
    batch.parent.mkdir(parents=True, exist_ok=True)
    jobs = [enqueue(run, args.upload_host, args.upload_root) for run in runs]
    plan['jobs'] = [str(job) for job in jobs]
    write_json(batch, plan)
    print(f'Upload audit: {batch}', flush=True)
    if not args.wait:
        return 0
    while True:
        states = [json.loads((job / 'status.json').read_text()).get('status')
                  if (job / 'status.json').exists() else 'queued' for job in jobs]
        counts = {state: states.count(state) for state in sorted(set(states))}
        print(json.dumps(counts), flush=True)
        if all(state in ('passed', 'failed') for state in states):
            plan['results'] = counts
            write_json(batch, plan)
            return 1 if 'failed' in states else 0
        time.sleep(10)


if __name__ == '__main__':
    raise SystemExit(main())
