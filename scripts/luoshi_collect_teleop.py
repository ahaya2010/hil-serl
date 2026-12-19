#!/usr/bin/env python3
"""Select one arm and collect numbered, force-enabled online-format episodes."""
import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for package in ('serl_robot_infra', 'serl_launcher', 'examples'):
    sys.path.insert(0, str(ROOT/package))
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')


def main():
    from luoshi_env.session_config import load, deployment, validate_record_paths
    from luoshi_env.teleop_collection import select_arm, collect
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--arm', choices=('left', 'right'), required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--backend', choices=('live', 'synthetic'), default='synthetic')
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--check', action='store_true', help='Validate configuration without opening hardware')
    parser.add_argument('--scripted', action='store_true')
    parser.add_argument('--ending', choices=('success', 'failure', 'aborted'), default='success')
    parser.add_argument('--seconds', type=float, default=120)
    parser.add_argument('--reset-seconds', type=float, default=120)
    parser.add_argument('--reset-pose', type=Path, help='Taught pose for this arm (luoshi-reset-pose-v1)')
    parser.add_argument('--reset-kind', choices=('fixed', 'withdraw-then-fixed'), default='fixed')
    parser.add_argument('--withdraw-distance-m', type=float, help='Confirmed distance along flange -Z before returning')
    parser.add_argument('--reset-speed-scale', type=float, default=.2, help='Reset-only speed multiplier in (0,1]')
    parser.add_argument('--max-episodes', type=int, default=0, help='0 until operator quits')
    parser.add_argument('--mouse-path')
    parser.add_argument('--preview-camera')
    parser.add_argument('--preview-port', type=int, help='Default: left 39206, right 39208 (39207 is the dashboard)')
    parser.add_argument('--compress-raw', action='store_true')
    parser.add_argument('--sdk-root', type=Path, default=ROOT/'xcore/xcoresdk_python-v0.7.1.ar_6')
    args = parser.parse_args()
    if args.preview_port is None:
        args.preview_port = {'left': 39206, 'right': 39208}[args.arm]
    if args.backend == 'live' and (args.scripted or (not args.check and not args.execute)):
        parser.error('Live collection requires --execute and interactive input')
    if args.max_episodes < 0 or (args.scripted and not args.max_episodes):
        parser.error('Scripted collection requires positive --max-episodes; otherwise use 0 or greater')
    if not all(0 < value < float('inf') for value in (args.seconds, args.reset_seconds)):
        parser.error('Durations must be finite and positive')
    for key in ('config', 'data_root', 'sdk_root'):
        setattr(args, key, getattr(args, key).resolve())
    if args.data_root == ROOT/'xcore' or ROOT/'xcore' in args.data_root.parents:
        parser.error('Recording outputs must be outside xcore')
    config = select_arm(load(args.config), args.arm)
    from luoshi_env.force_telemetry import configuration as force_configuration
    force_configuration(config, args.backend)
    from luoshi_env.fixed_pose_reset import load_target
    if not 0 < args.reset_speed_scale <= 1:
        parser.error('--reset-speed-scale must be in (0,1]')
    pose = args.reset_pose or config['arms'][args.arm].get('manual_reset_pose_path')
    if pose:
        pose = Path(pose)
        pose = pose if pose.is_absolute() else ROOT/pose
        load_target(pose, args.arm)
        config['arms'][args.arm]['manual_reset_pose_path'] = str(pose.resolve())
    elif not args.check:
        parser.error('Teach a reset pose for the selected arm and supply --reset-pose')
    if args.reset_kind == 'withdraw-then-fixed':
        if args.withdraw_distance_m is None or not 0 < args.withdraw_distance_m < float('inf'):
            parser.error('Confirm flange -Z withdrawal and supply positive --withdraw-distance-m')
        config['success_reset'] = dict(kind='withdraw_then_fixed', withdraw_distance_m=args.withdraw_distance_m)
    validate_record_paths(config, args.backend, args.data_root/args.arm/'online-preflight', args.data_root/args.arm/'replay')
    arms, cameras = deployment(config, args.backend)
    if args.preview_camera and args.preview_camera not in cameras:
        parser.error('--preview-camera must name a configured camera')
    if args.check:
        print(f'配置检查通过：控制臂={list(arms)}；相机={list(cameras)}；力反馈={list(config["force_telemetry"]["arms"])}')
        print(f'数据目录：{args.data_root/args.arm}；未连接设备。')
        print(f'预览地址：http://127.0.0.1:{args.preview_port}')
        return 0
    args.checkpoint = args.reward_acceptance = None
    args.policy_sampling, args.policy_seed = 'deterministic', None
    args.persistent_capture = True
    args.allow_experimental_policy = args.upload_success = False
    return collect(args, config)


if __name__ == '__main__':
    raise SystemExit(main())
