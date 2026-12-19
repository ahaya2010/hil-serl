#!/usr/bin/env python3
"""Continuous single-arm insertion demos with a configured independent reset."""
import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for package in ('serl_robot_infra', 'serl_launcher', 'examples'):
    sys.path.insert(0, str(ROOT / package))
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')


def main():
    from luoshi_env.continuous_collection import collect
    from luoshi_env.session_config import load, validate_record_paths
    from luoshi_env.episode_upload import add_upload_arguments, validate_upload_arguments

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--buffers', type=Path, required=True)
    parser.add_argument('--backend', choices=('live', 'synthetic'), default='synthetic')
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--scripted', action='store_true')
    parser.add_argument('--ending', choices=('success', 'failure', 'aborted'), default='success')
    parser.add_argument('--persistent-capture', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--seconds', type=float, default=120)
    parser.add_argument('--reset-seconds', type=float, default=15)
    parser.add_argument('--max-episodes', type=int, default=0, help='0 repeats until q/error')
    parser.add_argument('--mouse-path')
    parser.add_argument('--compress-raw', action='store_true')
    add_upload_arguments(parser)
    parser.add_argument('--preview-camera', help='Mirror a configured camera without a second SDK connection')
    parser.add_argument('--preview-port', type=int, default=39206)
    parser.add_argument('--sdk-root', type=Path, default=ROOT/'xcore/xcoresdk_python-v0.7.1.ar_6')
    args = parser.parse_args()
    validate_upload_arguments(parser, args)
    if args.backend == 'live' and (not args.execute or args.scripted):
        parser.error('Live requires --execute and interactive input')
    if args.scripted and not args.max_episodes:
        parser.error('Synthetic scripted tests require a finite --max-episodes')
    if args.max_episodes < 0 or not all(0 < v < float('inf') for v in (args.seconds, args.reset_seconds)):
        parser.error('Invalid episode count or duration')
    for key in ('config', 'data_root', 'buffers', 'sdk_root'):
        setattr(args, key, getattr(args, key).resolve())
    if any(path == ROOT/'xcore' or ROOT/'xcore' in path.parents
           for path in (args.data_root, args.buffers)):
        parser.error('Recording outputs must be outside xcore')
    config = load(args.config)
    validate_record_paths(config, args.backend, args.data_root/'demo-preflight', args.buffers)
    args.checkpoint = args.reward_acceptance = None
    args.policy_sampling, args.policy_seed = 'deterministic', None
    args.allow_experimental_policy = False
    return collect(args, config)


if __name__ == '__main__':
    raise SystemExit(main())
