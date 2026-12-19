#!/usr/bin/env python3
"""Record wide SpaceMouse teleoperation about the native startup TCP pose.

Without --execute, generate and validate the configuration without opening
hardware. Each run builds its own backend, leaving the small-workspace binary
and local deployment files intact.
"""

import argparse
import copy
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "serl_robot_infra"))

from build_fr3_usb import build
from record_fr3_usb import validate_config
from usb_insertion.recording import atomic_json
from usb_insertion.sources import native_environment

PROFILE = "wide-teleop-v2"
CALIBRATION_FIELDS = (
    "reviewed", "system_image", "expected_server_version", "expected_robot_model",
    "expected_m_ee_kg", "expected_m_load_kg", "F_T_EE", "EE_T_K", "EE_T_TCP",
    "F_x_Cee", "F_x_Cload", "I_ee", "I_load", "q_min", "q_max",
    "translation_only",
)
CAPS = {
    "linear_speed_m_s": .05,
    "angular_speed_rad_s": .3,
    "linear_acceleration_m_s2": .15,
    "angular_acceleration_rad_s2": .8,
    "joint_speed_rad_s": .3,
    "joint_step_rad": .001,
    "joint_acceleration_rad_s2": .8,
    "joint_jerk_rad_s3": 10.,
    "smoothing_seconds": .6,
    "tracking_error_rad": .01,
    # Retain inherited limits for helper callers without explicit overrides.
    # The wide launcher always passes its --force-limit / --torque-limit values.
    "force_limit_N": 10.,
    "torque_limit_Nm": 3.,
}


def bounded(value, maximum, name):
    if isinstance(value, bool) or not np.isfinite(value) or not 0 < value <= maximum:
        raise ValueError(f"{name} must be finite and in (0, {maximum}]")
    return float(value)


def make_limits(base, config, extent, angle_deg, offset_low=None, offset_high=None,
                linear_speed=.05, angular_speed=.3, smoothing=.6,
                controller="joint-impedance", joint_stiffness=None, cartesian_stiffness=None,
                force_limit=None, torque_limit=None):
    """Reuse deployment fingerprints, explicitly replace the workspace scope."""
    validate_config(config, execute=True)
    if base.get("reviewed") is not True:
        raise ValueError("Base deployment limits must already be reviewed")
    if base["EE_T_TCP"] != config["EE_T_TCP"]:
        raise ValueError("Base limits and acquisition TCP differ")
    if base.get("translation_only", False) != config.get("translation_only", False):
        raise ValueError("Base limits and acquisition translation_only differ")
    extent = bounded(extent, 1., "extent-m")
    angle = np.deg2rad(bounded(angle_deg, 180., "angle-deg"))
    if extent < .005 or angle_deg < 1:
        raise ValueError("Use extent >= 0.005 m and angle >= 1 degree for boundary margins")
    if (offset_low is None) != (offset_high is None):
        raise ValueError("Supply both --offset-low and --offset-high")
    low = np.asarray(offset_low if offset_low is not None else [-extent] * 3, dtype=float)
    high = np.asarray(offset_high if offset_high is not None else [extent] * 3, dtype=float)
    if (low.shape != (3,) or high.shape != (3,)
            or not np.isfinite(low).all() or not np.isfinite(high).all()
            or np.any(low > -.001) or np.any(high < .001)
            or np.any(low < -1.) or np.any(high > 1.)):
        raise ValueError("Offsets must enclose zero by >= 1 mm and stay within +/- 1 m")
    limits = {key: copy.deepcopy(base[key]) for key in CALIBRATION_FIELDS if key in base}
    for key, cap in CAPS.items():
        if key not in ("force_limit_N", "torque_limit_Nm", "tracking_error_rad"):
            limits[key] = cap
            continue
        value = base[key]
        if isinstance(value, bool) or not np.isfinite(value) or value <= 0:
            raise ValueError(f"Invalid base deployment limit: {key}")
        limits[key] = min(float(value), cap)
    limits["linear_speed_m_s"] = bounded(linear_speed, .1, "linear-speed")
    limits["angular_speed_rad_s"] = bounded(angular_speed, .5, "angular-speed")
    limits["smoothing_seconds"] = bounded(smoothing, 1.5, "smoothing-seconds")
    if force_limit is not None:
        limits["force_limit_N"] = bounded(force_limit, 50., "force-limit")
        limits["force_limit_source"] = "wide_teleop_launch_parameter"
    if torque_limit is not None:
        limits["torque_limit_Nm"] = bounded(torque_limit, 40., "torque-limit")
        limits["torque_limit_source"] = "wide_teleop_launch_parameter"
    if smoothing < .1:
        raise ValueError("smoothing-seconds must be at least 0.1")
    limits.update(
        profile=PROFILE,
        controller=controller,
        collision_profile="preserve",
        workspace_origin="startup_tcp",
        workspace_offset_low=low.tolist(),
        workspace_offset_high=high.tolist(),
        workspace_shape="box",
        session_angle_rad=float(angle),
        review_notes=(
            "Deployment fingerprint inherited; workspace selected for this launch. "
            "Origin captured once by the native backend before control. "
            "Workspace reachability and full-arm collision clearance are not certified."
        ),
    )
    if controller not in ("joint-impedance", "cartesian-impedance"):
        raise ValueError("Unknown internal controller")
    for name, values, mode, lower, upper in (
        ("joint_stiffness", joint_stiffness, "joint-impedance", [0.]*7, [14250.]*7),
        ("cartesian_stiffness", cartesian_stiffness, "cartesian-impedance",
         [10.]*3+[1.]*3, [3000.]*3+[300.]*3),
    ):
        if values is None:
            continue
        stiffness = np.asarray(values, dtype=float)
        if (controller != mode or stiffness.shape != (len(lower),)
                or not np.isfinite(stiffness).all()
                or np.any(stiffness < lower) or np.any(stiffness > upper)):
            raise ValueError(f"Invalid {name} or controller/stiffness mismatch")
        limits[name] = stiffness.tolist()
    return limits


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--execute", action="store_true", help="Start real recording and control")
    result.add_argument("--seconds", type=float, default=0, help="0 = continuous; otherwise <= 600 s")
    result.add_argument("--mode", choices=("translation", "rotation", "all"), default="all")
    result.add_argument("--controller", choices=("joint-impedance", "cartesian-impedance"),
                        default="joint-impedance",
                        help="Internal controller; both follow the same quintic joint-position generator")
    result.add_argument("--joint-stiffness", nargs=7, type=float, metavar="K",
                        help="Optional J1..J7 stiffness in Nm/rad, 0..14250; otherwise preserve robot setting")
    result.add_argument("--cartesian-stiffness", nargs=6, type=float, metavar="K",
                        help="Optional K-frame XYZ/RPY stiffness: 10..3000 N/m, 1..300 Nm/rad")
    result.add_argument("--extent-m", type=float, default=.6, help="Default half-width along EACH base axis, <= 1 m")
    result.add_argument("--angle-deg", type=float, default=180, help="Orientation distance from startup, 1..180 degrees")
    result.add_argument("--linear-speed", type=float, default=.05, help="m/s, <= 0.1")
    result.add_argument("--angular-speed", type=float, default=.3, help="rad/s, <= 0.5")
    result.add_argument("--smoothing-seconds", type=float, default=.6, help="Minimum quintic horizon, 0.1..1.5 s")
    result.add_argument("--force-limit", type=float, default=50.,
                        help="Software K-frame external-force norm limit in N, default 50, maximum 50; robot collision settings preserved")
    result.add_argument("--torque-limit", type=float, default=40.,
                        help="Software K-frame external-torque norm limit in Nm, default 40, maximum 40; robot collision settings preserved")
    result.add_argument("--offset-low", nargs=3, type=float, metavar=("X", "Y", "Z"),
                        help="Base-axis lower position offsets in meters, relative to startup TCP")
    result.add_argument("--offset-high", nargs=3, type=float, metavar=("X", "Y", "Z"))
    result.add_argument("--hold-only", action="store_true", help="With --execute: zero-input commissioning")
    result.add_argument("--control-cpu", type=int,
                        help="Pin only the 1 kHz control thread; overrides FR3_CONTROL_CPU/local control_cpu")
    result.add_argument("--no-gripper", action="store_true", help="Keep fixed gripper; disable keyboard open/close")
    result.add_argument("--gripper-open-width", type=float, default=.08, help="m")
    result.add_argument("--gripper-close-width", type=float, default=0., help="m; close/grasp target")
    result.add_argument("--gripper-force", type=float, default=20., help="N, <= 40")
    result.add_argument("--gripper-speed", type=float, default=.02, help="m/s, <= 0.05")
    result.add_argument("--compact-images", action="store_true",
                        help="Save policy crops only, without raw RGB/depth")
    result.add_argument("--acquisition", type=Path,
                        default=ROOT / "configs/local/fr3_usb_free_space_acquisition.json")
    result.add_argument("--base-limits", type=Path,
                        default=ROOT / "configs/local/fr3_usb_free_space_v3_limits.json")
    result.add_argument("--native-dir", type=Path, default=ROOT / "runs/fr3_usb_insert",
                        help="Existing pinned libfranka/dependency directory")
    result.add_argument("--output", type=Path, help="New run directory; never overwrites an existing run")
    return result


def main(argv=None):
    arguments = parser()
    args = arguments.parse_args(argv)
    if not np.isfinite(args.seconds) or not 0 <= args.seconds <= 600:
        arguments.error("--seconds must be finite and in [0, 600]")
    if args.hold_only and not args.execute:
        arguments.error("--hold-only requires --execute")
    config = json.loads(args.acquisition.read_text())
    cpu_setting = (args.control_cpu if args.control_cpu is not None else
                   os.environ.get("FR3_CONTROL_CPU", config.get("control_cpu")))
    if cpu_setting is not None:
        if isinstance(cpu_setting, bool) or str(cpu_setting) != str(int(cpu_setting)):
            raise ValueError("control_cpu must be an integer CPU index")
        control_cpu = int(cpu_setting)
        if control_cpu not in os.sched_getaffinity(0):
            raise ValueError("control_cpu is outside the allowed CPU set")
        os.environ["FR3_CONTROL_CPU"] = str(control_cpu)
        config["control_cpu"] = control_cpu
    config.pop("gripper", None)
    config["input_motion_mode"] = args.mode
    config["input_enable_mode"] = "toggle"
    config["input_deadzone_mode"] = "continuous"
    if args.compact_images:
        config["save_raw"] = False
    base = json.loads(args.base_limits.read_text())
    limits = make_limits(base, config, args.extent_m, args.angle_deg, args.offset_low, args.offset_high,
                         args.linear_speed, args.angular_speed, args.smoothing_seconds,
                         args.controller, args.joint_stiffness, args.cartesian_stiffness,
                         args.force_limit, args.torque_limit)
    if not args.no_gripper:
        opening = bounded(args.gripper_open_width, .08, "gripper-open-width")
        closing = args.gripper_close_width
        if not np.isfinite(closing) or not 0 <= closing < opening:
            raise ValueError("gripper-close-width must be >= 0 and < open width")
        config["gripper"] = dict(enabled=True, open_width_m=opening, close_width_m=closing,
            force_N=bounded(args.gripper_force, 40, "gripper-force"),
            speed_m_s=bounded(args.gripper_speed, .05, "gripper-speed"),
            epsilon_inner_m=.005, epsilon_outer_m=.08)
    if set(config.get("cameras", [])) != {"wrist_1", "side_policy"}:
        raise ValueError("Wide recording requires wrist_1 and side_policy camera configuration")
    if args.execute and not os.environ.get("FR3_ROBOT_HOST"):
        host_file = ROOT / "configs/local/fr3_usb_host.txt"
        host = host_file.read_text().strip() if host_file.is_file() else ""
        if not host:
            raise ValueError("Set FR3_ROBOT_HOST or configs/local/fr3_usb_host.txt")
        os.environ["FR3_ROBOT_HOST"] = host
    output = (args.output or ROOT / "runs/fr3_wide_teleop" /
              f"{datetime.now():%Y%m%d-%H%M%S}-{time.time_ns()}").resolve()
    output.mkdir(parents=True, exist_ok=False)
    limits["motion_trace_path"] = str(output / "recording/motion-trace.bin")
    config["motion_diagnostics"] = True
    atomic_json(output / "acquisition.json", config)
    atomic_json(output / "limits.json", limits)
    sources = [Path(__file__), Path(__file__).with_suffix(".sh"),
               ROOT / "scripts/record_fr3_usb.py",
               ROOT / "scripts/plot_fr3_motion.py",
               ROOT / "scripts/build_fr3_usb.py",
               *sorted((ROOT / "serl_robot_infra/usb_insertion").glob("*.py")),
               *sorted((ROOT / "serl_robot_infra/usb_insertion").glob("*.hpp")),
               ROOT / "serl_robot_infra/usb_insertion/native_bridge.cpp",
               ROOT / "serl_robot_infra/usb_insertion/wide_teleop.cpp"]
    fingerprints = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in sources}
    atomic_json(output / "launch.json", dict(
        profile=PROFILE, execute_requested=args.execute, hardware_validated=False,
        seconds=args.seconds, mode=args.mode, controller=args.controller,
        base_limits_sha256=hashlib.sha256(args.base_limits.read_bytes()).hexdigest(),
        acquisition_sha256=hashlib.sha256(args.acquisition.read_bytes()).hexdigest(),
        control_cpu=config.get("control_cpu"),
        source_sha256=fingerprints,
    ))
    binary = output / "fr3_wide_usb_bridge"
    print("编译本轮独立控制器并离线校验配置……", flush=True)
    build(args.native_dir, ROOT / "serl_robot_infra/usb_insertion/wide_teleop.cpp", binary)
    subprocess.run([str(binary), "--check-limits", str(output / "limits.json")],
                   env=native_environment(args.native_dir), check=True)
    if any(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest
           for name, digest in fingerprints.items()):
        raise RuntimeError("启动期间源码发生改变，本轮未连接硬件。请等待修改完成后重新启动。")
    atomic_json(output / "backend.json", dict(sha256=hashlib.sha256(binary.read_bytes()).hexdigest()))
    print(f"本轮配置目录: {output}\n"
          f"启动时当前 TCP 为原点；按各轴盒子限制，无球形半径截断；姿态上限 {args.angle_deg:g}°。\n"
          f"平移 {limits['linear_speed_m_s']*1000:g} mm/s；旋转 {limits['angular_speed_rad_s']:g} rad/s；"
          f"模式 {args.mode}。\n"
          "连续死区 + 临界阻尼速度响应 + C2 五次曲线；结束后自动生成运动诊断图。\n"
          f"基坐标相对位置范围: {limits['workspace_offset_low']} .. {limits['workspace_offset_high']} m。\n"
          "保持已有机器人碰撞配置；软件力/力矩上限 "
          f"{limits['force_limit_N']:g} N / {limits['torque_limit_Nm']:g} Nm。",
          flush=True)
    print(f"实时控制线程 CPU: {config.get('control_cpu', '由系统调度')}；规划/图像线程不使用 FIFO 99。",
          flush=True)
    stiffness = limits.get("joint_stiffness", limits.get("cartesian_stiffness"))
    print(f"控制方式：关节位置轨迹 + 内置 {args.controller}；"
          f"刚度：{stiffness if stiffness is not None else '保持机器人当前设置（本程序未读取数值）'}。",
          flush=True)
    if not args.execute:
        print("离线校验完成，未连接机器人、鼠标或相机。加入 --execute 才启动真机采集。")
        return 0
    print("现场须确认整臂、工具、相机和线缆路径净空，机器人静止、Idle、FCI 激活。\n"
          "等待 READY；左键单击开始/暂停遥操作采集。右键正常结束保存；Ctrl-C 中断；急停用现场按钮。\n"
          "五次多项式连续插补，1 kHz 下发；暂停时平滑减速，需要留出停止距离。\n"
          "键盘 1/2/3 = 平移/旋转/六轴；c 闭合、o 打开（自动暂停并停稳后执行）；x 取消/停夹爪；q 保存结束。\n"
          "不会自动回原点。新进程会从届时的位置重新定原点。",
          flush=True)
    command = [
        sys.executable, str(ROOT / "scripts/record_fr3_usb.py"),
        "--config", str(output / "acquisition.json"), "--limits", str(output / "limits.json"),
        "--native-dir", str(args.native_dir.resolve()), "--native-binary", str(binary),
        "--output", str(output / "recording"), "--seconds", str(args.seconds),
        "--motion-mode", args.mode, "--finish-on-stop-button", "--execute",
        "--keyboard",
    ]
    if args.hold_only:
        command.append("--hold-only")
    # Replace the launcher so Ctrl-C and process shutdown reach the recorder.
    os.execv(sys.executable, command)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"大范围遥操作未启动/启动失败: {error}", file=sys.stderr)
        raise SystemExit(1)
