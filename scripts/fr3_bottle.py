#!/usr/bin/env python3
"""Read-only FR3/D405 preflight, waypoint teaching and offline bottle planning.

This entry point never sends robot, gripper, recovery or configuration commands.
It deliberately does not import the legacy ROS/Gym environment during preflight.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import resource
import shutil
import subprocess
import sys
import uuid

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_NATIVE = ROOT / "runs/fr3_bottle/native"
DEFAULT_CONFIG = ROOT / "configs/local/fr3_bottle.json"
WAYPOINT_NAMES = ("home", "pregrasp", "grasp", "lift", "preplace", "place", "retreat")
REVIEW_KEYS = (
    "path_and_all_links_clear",
    "camera_mount_and_cable_clear",
    "end_effector_payload_verified",
    "bottle_grip_parameters_verified",
    "placement_height_verified",
    "stop_behavior_verified",
)
PAYLOAD_FIELDS = {
    "m_ee_kg": (), "m_load_kg": (),
    "F_x_Cee": (3,), "F_x_Cload": (3,), "I_ee": (9,), "I_load": (9,),
}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def new_run(kind):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    directory = ROOT / "runs/fr3_bottle" / f"{kind}-{stamp}-{uuid.uuid4().hex[:6]}"
    directory.mkdir(parents=True, exist_ok=False)
    return directory


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def run_native(path, arguments, timeout=20):
    if not Path(path).is_file():
        return {"ok": False, "error": f"Build the native tool first: {path}"}
    try:
        process = subprocess.run(
            [str(path), *map(str, arguments)], capture_output=True, text=True,
            timeout=timeout, check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"ok": False, "error": str(error)}
    result = {"ok": process.returncode == 0, "returncode": process.returncode}
    if process.stdout:
        try:
            result["data"] = json.loads(process.stdout)
        except json.JSONDecodeError:
            result["stdout"] = process.stdout.strip()
    if process.stderr:
        result["stderr"] = process.stderr.strip()
    return result


def realtime_status():
    kernel = platform.release()
    flag = Path("/sys/kernel/realtime")
    config = Path("/boot") / f"config-{kernel}"
    is_rt = flag.exists() and flag.read_text().strip() == "1"
    if config.exists():
        is_rt = is_rt or "CONFIG_PREEMPT_RT=y" in config.read_text().splitlines()
    priority_soft, priority_hard = resource.getrlimit(resource.RLIMIT_RTPRIO)
    memory_soft, memory_hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)
    return {
        "kernel": kernel,
        "preempt_rt": is_rt,
        "rtprio_soft": priority_soft,
        "rtprio_hard": priority_hard,
        "priority_limit_at_least_80": priority_soft >= 80 or priority_soft == resource.RLIM_INFINITY,
        "memlock_soft": memory_soft, "memlock_hard": memory_hard,
        "memlock_unlimited": memory_soft == resource.RLIM_INFINITY,
        "note": "Kernel/limit inspection only; scheduling and 1 kHz network acceptance remain required.",
    }


def configuration_status(config):
    blockers = []
    for section, keys in (
        ("task", ("bottle_mass_kg", "bottle_diameter_m", "bottle_length_m",
                  "bottle_orientation", "bottle_contains_water", "placement_on_same_table")),
        ("workspace", ("ee_min_m", "ee_max_m")),
        ("gripper", ("measured_max_width_m", "open_width_m", "grasp_width_m",
                     "grasp_force_n", "speed_m_s", "epsilon_inner_m", "epsilon_outer_m")),
    ):
        for key in keys:
            if config.get(section, {}).get(key) is None:
                blockers.append(f"Missing measurement/confirmation: {section}.{key}")
    for name in WAYPOINT_NAMES:
        if name not in config.get("waypoints", {}):
            blockers.append(f"Missing waypoint: {name}")
        else:
            try:
                payload_snapshot(config["waypoints"][name], name)
            except (ValueError, KeyError, TypeError) as error:
                blockers.append(f"Waypoint payload not verified: {error}")
    try:
        prepare_plan(config)
    except (ValueError, KeyError, TypeError) as error:
        blockers.append(f"Offline path not valid: {error}")
    blockers.extend(f"Onsite review pending: {key}" for key in REVIEW_KEYS
                    if config.get("onsite_review", {}).get(key) is not True)
    return blockers


def status(args):
    blockers = configuration_status(json.loads(args.config.read_text()))
    print(json.dumps({"config": str(args.config), "motion_sent": False,
                      "configuration_blockers": blockers,
                      "live_executor_implemented": False}, indent=2))
    return 1 if blockers else 0


def latency_summary(raw, duration_s, maximum_us):
    threads = raw.get("thread", {})
    if len(threads) != 1:
        raise ValueError("Expected one cyclictest measurement thread")
    thread = next(iter(threads.values()))
    cycles = thread["cycles"]
    maximum = thread["max"]
    if (isinstance(cycles, bool) or not isinstance(cycles, int) or cycles < duration_s * 900
            or isinstance(maximum, bool) or not isinstance(maximum, (int, float))
            or not np.isfinite(maximum) or maximum < 0):
        raise ValueError("Incomplete or invalid cyclictest measurements")
    return {"cycles": cycles, "maximum_latency_us": maximum,
            "candidate_maximum_us": maximum_us, "within_candidate_limit": maximum <= maximum_us}


def rt_check(args):
    if args.cpu not in os.sched_getaffinity(0):
        raise ValueError("CPU must be in the current process affinity set")
    binary = shutil.which("cyclictest")
    if not binary:
        raise ValueError("Install rt-tests before running the scheduling check")
    directory = new_run("rt-check")
    output = directory / "cyclictest.json"
    command = [binary, f"--duration={args.duration}s", f"--affinity={args.cpu}",
               "--threads=1", "--priority=80", "--policy=fifo", "--interval=1000",
               "--mlockall", "--default-system", "--quiet", f"--json={output}"]
    report = {"created_utc": utc_now(), "realtime": realtime_status(),
              "cpu": args.cpu, "duration_s": args.duration, "load_label": args.load_label,
              "command": command, "motion_sent": False,
              "scope": "Scheduling diagnostic only; does not certify FCI or authorize motion"}
    governor = Path(f"/sys/devices/system/cpu/cpu{args.cpu}/cpufreq/scaling_governor")
    report["power_management"] = {
        "scaling_governor": governor.read_text().strip() if governor.exists() else None,
        "cpu_dma_latency_writable": os.access("/dev/cpu_dma_latency", os.W_OK),
        "system_tuning_requested": False,
    }
    try:
        process = subprocess.run(command, capture_output=True, text=True,
                                 timeout=args.duration + 15, check=False)
        report.update(returncode=process.returncode, stdout=process.stdout, stderr=process.stderr)
        if process.returncode != 0:
            raise ValueError("cyclictest failed; see process output in report")
        report["latency"] = latency_summary(json.loads(output.read_text()), args.duration, args.max_latency_us)
        report["diagnostic_passed"] = bool(
            report["realtime"]["preempt_rt"] and report["realtime"]["priority_limit_at_least_80"]
            and report["realtime"]["memlock_unlimited"] and report["latency"]["within_candidate_limit"])
    except (OSError, ValueError, KeyError, TypeError, subprocess.TimeoutExpired) as error:
        report.update(diagnostic_passed=False, error=str(error))
    write_json(directory / "report.json", report)
    print(json.dumps({"report": str(directory / "report.json"),
                      "diagnostic_passed": report["diagnostic_passed"],
                      "latency": report.get("latency"), "motion_sent": False}, indent=2))
    return 0 if report["diagnostic_passed"] else 1


def preflight(args):
    directory = new_run("preflight")
    versions = {}
    for package in ("numpy", "pyrealsense2", "opencv-python"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    report = {
        "created_utc": utc_now(), "python": sys.version,
        "packages": versions, "realtime": realtime_status(),
        "motion_sent": False,
        "native_d405": run_native(args.native_dir / "d405_capture", ["--list"]),
    }
    try:
        import pyrealsense2 as rs
        report["python_d405"] = [
            {"name": device.get_info(rs.camera_info.name),
             "serial": device.get_info(rs.camera_info.serial_number)}
            for device in rs.context().query_devices()
            if "405" in device.get_info(rs.camera_info.name)
        ]
    except Exception as error:
        report["python_d405"] = {"error": str(error)}
    blockers = []
    if not report["realtime"]["preempt_rt"]:
        blockers.append("PREEMPT_RT kernel is not active")
    if not report["realtime"]["priority_limit_at_least_80"]:
        blockers.append("Real-time priority permissions are not configured")
    if not report["realtime"]["memlock_unlimited"]:
        blockers.append("Unlimited locked memory is not configured")
    if not os.environ.get("FR3_ROBOT_HOST"):
        report["robot"] = {"ok": False, "error": "FR3_ROBOT_HOST is not set; robot read skipped"}
    else:
        report["robot"] = run_native(args.native_dir / "fr3_read_state", ["--all"])
    if not report["robot"]["ok"]:
        blockers.append("Arm and gripper programmatic state reads have not both succeeded")
    else:
        arm = report["robot"].get("data", {}).get("arm", {})
        if arm.get("has_errors") or arm.get("robot_mode") != 1:
            blockers.append("Robot is not idle without errors")
        dq = np.asarray(arm.get("dq", []), dtype=float)
        if dq.shape != (7,) or not np.all(np.isfinite(dq)) or np.max(np.abs(dq)) > 0.01:
            blockers.append("Robot stationary state has not been verified")
    devices = report["native_d405"].get("data", {}).get("devices", [])
    if not report["native_d405"]["ok"] or not devices:
        blockers.append("Native D405 enumeration has not succeeded")
    try:
        report["configuration_blockers"] = configuration_status(json.loads(args.config.read_text()))
    except (OSError, ValueError, KeyError, TypeError) as error:
        report["configuration_blockers"] = [f"Configuration unavailable/invalid: {error}"]
    blockers.extend(report["configuration_blockers"])
    blockers.append("Scheduling under task load and 1 kHz control/stop acceptance remain required")
    blockers.append("Live motion executor has not been implemented or validated")
    report["ready_for_motion"] = False
    report["motion_prerequisite_blockers"] = blockers
    write_json(directory / "preflight.json", report)
    print(json.dumps({"report": str(directory / "preflight.json"), "blockers": blockers}, indent=2))
    return 1 if blockers else 0


def capture(args):
    import cv2

    directory = new_run("camera")
    serial = args.serial or os.environ.get("FR3_D405_SERIAL", "")
    result = run_native(
        args.native_dir / "d405_capture", [directory, serial, args.frames],
        timeout=15 + args.frames * 2,
    )
    write_json(directory / "process.json", result)
    if not result["ok"]:
        print(json.dumps({"report": str(directory / "process.json"), "error": result}, indent=2))
        return 1
    report = json.loads((directory / "camera.json").read_text())
    color = cv2.imread(str(directory / "color.ppm"), cv2.IMREAD_COLOR)
    depth = cv2.imread(str(directory / "depth.pgm"), cv2.IMREAD_UNCHANGED)
    if color is None or depth is None or depth.dtype != np.uint16 or color.shape[:2] != depth.shape:
        raise ValueError("Native RGB-D snapshot cannot be decoded consistently")
    metric = depth.astype(np.float32) * report["depth_scale_m"]
    valid = metric[depth > 0]
    report["aligned_valid_depth_fraction"] = float(np.mean(depth > 0))
    report["median_valid_depth_m"] = float(np.median(valid)) if valid.size else None
    report["color_shape"] = list(color.shape)
    report["depth_shape"] = list(depth.shape)
    samples = report["samples"]
    increasing = {}
    for stream in ("color", "depth"):
        numbers = [sample[f"{stream}_number"] for sample in samples]
        stamps = [sample[f"{stream}_timestamp_ms"] for sample in samples]
        clocks = {sample[f"{stream}_clock"] for sample in samples}
        increasing[stream] = {
            "frame_numbers": all(right > left for left, right in zip(numbers, numbers[1:])),
            "timestamps": all(right > left for left, right in zip(stamps, stamps[1:])),
            "single_clock_domain": len(clocks) == 1,
        }
    report["increasing_samples"] = increasing
    report["capture_quality_passed"] = bool(
        valid.size and color.std() > 1 and all(all(flags.values()) for flags in increasing.values())
    )
    report["scope"] = "Stationary camera check; no bottle detection, hand-eye calibration or robot synchronization"
    for filename, value in (("color.png", color), ("depth.png", depth)):
        if not cv2.imwrite(str(directory / filename), value):
            raise OSError(f"Could not write {filename}")
    np.save(directory / "depth_m.npy", metric)
    # Display 0.07–0.50 m for the D405 close-range scene; zeros remain black.
    normalized = np.clip((metric - 0.07) / 0.43 * 255, 0, 255).astype(np.uint8)
    depth_view = cv2.applyColorMap(255 - normalized, cv2.COLORMAP_TURBO)
    depth_view[depth == 0] = 0
    if not cv2.imwrite(str(directory / "preview.png"), np.concatenate([color, depth_view], axis=1)):
        raise OSError("Could not write preview")
    write_json(directory / "camera.json", report)
    print(json.dumps({
        "report": str(directory / "camera.json"), "preview": str(directory / "preview.png"),
        "quality_passed": report["capture_quality_passed"],
        "valid_depth_fraction": report["aligned_valid_depth_fraction"],
    }, indent=2))
    return 0 if report["capture_quality_passed"] else 1


def zed_capture(args):
    import cv2

    directory = new_run("zed-camera")
    arguments = (["--list"] if args.list else
                 [directory, args.serial or os.environ.get("FR3_ZED_SERIAL", ""), args.frames])
    result = run_native(args.native_dir / "zed_capture", arguments, timeout=30 + args.frames * 2)
    write_json(directory / "process.json", result)
    if args.list or not result["ok"]:
        print(json.dumps({"report": str(directory / "process.json"), "result": result}, indent=2))
        return 0 if result["ok"] else 1
    report = json.loads((directory / "camera.json").read_text())
    left = cv2.imread(str(directory / "left.png"))
    right = cv2.imread(str(directory / "right.png"))
    samples = report["samples"]
    stamps = [sample["image_timestamp_ns"] for sample in samples]
    report["capture_quality_passed"] = bool(
        left is not None and right is not None and left.shape == right.shape
        and left.std() > 1 and right.std() > 1 and len(samples) == args.frames
        and all(second > first for first, second in zip(stamps, stamps[1:])))
    report["scope"] = "Global stereo RGB observation; no robot extrinsics, depth or clock synchronization"
    write_json(directory / "camera.json", report)
    print(json.dumps({"report": str(directory / "camera.json"), "image": str(directory / "left.png"),
                      "quality_passed": report["capture_quality_passed"], "motion_sent": False}, indent=2))
    return 0 if report["capture_quality_passed"] else 1


def transform(values, name):
    array = np.asarray(values, dtype=np.float64)
    if array.shape != (16,) or not np.all(np.isfinite(array)):
        raise ValueError(f"{name}: expected 16 finite column-major coefficients")
    matrix = array.reshape(4, 4, order="F")
    if not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-7, rtol=0):
        raise ValueError(f"{name}: invalid homogeneous row or incorrect transform layout")
    rotation = matrix[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5, rtol=0) or not np.isclose(
        np.linalg.det(rotation), 1, atol=1e-5, rtol=0
    ):
        raise ValueError(f"{name}: rotation is not in SO(3)")
    return matrix


def vector(values, name):
    array = np.asarray(values, dtype=np.float64)
    if array.shape != (3,) or not np.all(np.isfinite(array)):
        raise ValueError(f"{name}: expected three finite coordinates")
    return array


def positive(value, name, maximum=None):
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{name}: a measured positive value is required")
    result = float(value)
    if not np.isfinite(result) or result <= 0 or (maximum is not None and result > maximum):
        raise ValueError(f"{name}: invalid positive value or exceeds first-trial limit {maximum}")
    return result


def rotation_distance(first, second):
    return float(np.arccos(np.clip((np.trace(first[:3, :3].T @ second[:3, :3]) - 1) / 2, -1, 1)))


def payload_snapshot(waypoint, name):
    payload = {}
    for key, shape in PAYLOAD_FIELDS.items():
        if key not in waypoint:
            raise ValueError(f"{name}: missing payload field {key}; rebuild reader and teach again")
        raw = waypoint[key]
        if raw is None or isinstance(raw, bool):
            raise ValueError(f"{name}: invalid payload {key}")
        value = np.asarray(raw, dtype=float)
        if value.shape != shape or not np.all(np.isfinite(value)):
            raise ValueError(f"{name}: invalid payload {key}")
        if key in ("m_ee_kg", "m_load_kg") and (value < 0 or (key == "m_ee_kg" and value == 0)):
            raise ValueError(f"{name}: invalid payload mass {key}")
        if key in ("I_ee", "I_load"):
            matrix = value.reshape(3, 3, order="F")
            if (not np.allclose(matrix, matrix.T, atol=1e-9, rtol=0)
                    or np.min(np.linalg.eigvalsh(matrix)) < -1e-9):
                raise ValueError(f"{name}: invalid payload inertia {key}")
        payload[key] = value.tolist()
    return payload


def prepare_plan(config):
    if (config.get("schema") != "fr3-bottle-waypoints-v1" or config.get("frame") != "O_T_EE"
            or config.get("transform_layout") != "column_major"):
        raise ValueError("Expected fr3-bottle-waypoints-v1 in the driver EE frame, column major")
    task = config["task"]
    if task["bottle_orientation"] not in ("horizontal", "upright") or task["placement_on_same_table"] is not True:
        raise ValueError("The first-trial planner requires a fixed bottle orientation on the same table")
    if not isinstance(task["bottle_contains_water"], bool):
        raise ValueError("Whether the bottle contains water must be confirmed")
    for key in ("bottle_mass_kg", "bottle_diameter_m", "bottle_length_m"):
        positive(task[key], key)
    if task.get("bottle_capacity_ml") is not None:
        positive(task["bottle_capacity_ml"], "bottle_capacity_ml")
    low = vector(config["workspace"]["ee_min_m"], "ee_min_m")
    high = vector(config["workspace"]["ee_max_m"], "ee_max_m")
    if np.any(low >= high):
        raise ValueError("Workspace minimum must be strictly below maximum on every axis")
    gripper = config["gripper"]
    measured_max = positive(gripper["measured_max_width_m"], "measured_max_width_m")
    opening = positive(gripper["open_width_m"], "open_width_m")
    width = positive(gripper["grasp_width_m"], "grasp_width_m")
    inner = positive(gripper["epsilon_inner_m"], "epsilon_inner_m", 0.005)
    outer = positive(gripper["epsilon_outer_m"], "epsilon_outer_m", 0.005)
    positive(gripper["grasp_force_n"], "grasp_force_n", 40)
    positive(gripper["speed_m_s"], "gripper speed", 0.03)
    if opening > measured_max or opening <= width + 2 * outer or inner >= width:
        raise ValueError("Gripper opening/tolerance is inconsistent with measured limits")
    if abs(width - task["bottle_diameter_m"]) > 0.005:
        raise ValueError("Grasp width differs from measured bottle diameter by more than 5 mm")
    candidates = config["planning_candidates"]
    speed = positive(candidates["max_linear_speed_m_s"], "linear speed", 0.05)
    omega = positive(candidates["max_angular_speed_rad_s"], "angular speed", 0.1)
    proof = positive(candidates["proof_lift_m"], "proof lift", 0.05)
    clearance = positive(candidates["minimum_transfer_lift_m"], "transfer lift")
    tolerance = positive(candidates["carried_orientation_tolerance_rad"], "orientation tolerance", 0.05)
    poses, tool, payload = {}, None, None
    for name in WAYPOINT_NAMES:
        waypoint = config["waypoints"].get(name)
        if waypoint is None:
            raise ValueError(f"Teach the '{name}' waypoint before preparing the path")
        poses[name] = transform(waypoint["O_T_EE_column_major"], name)
        measured_tool = transform(waypoint["F_T_EE_column_major"], f"{name} F_T_EE")
        if tool is not None and not np.allclose(tool, measured_tool, atol=1e-6, rtol=0):
            raise ValueError("EE configuration changed between taught waypoints; teach again")
        tool = measured_tool
        measured_payload = payload_snapshot(waypoint, name)
        if payload is not None and any(
            not np.allclose(payload[key], measured_payload[key], atol=1e-7, rtol=0)
            for key in PAYLOAD_FIELDS
        ):
            raise ValueError("Payload configuration changed between taught waypoints; teach again")
        payload = measured_payload
    poses["proof_lift"] = poses["grasp"].copy()
    poses["proof_lift"][2, 3] += proof
    for name, pose in poses.items():
        if np.any(pose[:3, 3] < low) or np.any(pose[:3, 3] > high):
            raise ValueError(f"{name}: EE position outside the measured workspace")
    for upper, lower in (("pregrasp", "grasp"), ("lift", "grasp"),
                         ("preplace", "place"), ("retreat", "place")):
        if np.linalg.norm(poses[upper][:2, 3] - poses[lower][:2, 3]) > 0.005:
            raise ValueError(f"{upper}: first-trial approach/retreat must stay vertical within 5 mm")
        if poses[upper][2, 3] - poses[lower][2, 3] < clearance - 1e-9:
            raise ValueError(f"{upper}: insufficient measured clearance")
    if abs(poses["grasp"][2, 3] - poses["place"][2, 3]) > 0.005:
        raise ValueError("Same-table grasp/place heights differ by more than 5 mm")
    transfer_height = max(poses["grasp"][2, 3], poses["place"][2, 3]) + clearance
    if any(poses[name][2, 3] < transfer_height - 1e-9 for name in ("lift", "preplace")):
        raise ValueError("Transfer must clear both the grasp and placement heights")
    if poses["proof_lift"][2, 3] > poses["lift"][2, 3] + 1e-9:
        raise ValueError("Proof lift cannot exceed the taught transfer lift")
    for name in ("proof_lift", "lift", "preplace", "place"):
        if rotation_distance(poses["grasp"], poses[name]) > tolerance:
            raise ValueError(f"{name}: carried bottle orientation differs from the grasp")
    sequence = ("home", "pregrasp", "grasp", "proof_lift", "lift", "preplace", "place", "retreat")
    segments = []
    for start, end in zip(sequence, sequence[1:]):
        distance = float(np.linalg.norm(poses[end][:3, 3] - poses[start][:3, 3]))
        angle = rotation_distance(poses[start], poses[end])
        segments.append({
            "from": start, "to": end, "translation_m": distance, "rotation_rad": angle,
            # Peak derivative of 10*u^3 - 15*u^4 + 6*u^5 is 1.875.
            "minimum_quintic_duration_s": max(2.0, 1.875 * distance / speed, 1.875 * angle / omega),
            "target_O_T_EE_column_major": poses[end].reshape(-1, order="F").tolist(),
        })
    review = config.get("onsite_review", {})
    return {
        "schema": "fr3-bottle-review-plan-v1", "created_utc": utc_now(),
        "mode": "offline_review", "motion_sent": False, "live_executor_implemented": False,
        "start_O_T_EE_column_major": poses["home"].reshape(-1, order="F").tolist(),
        "F_T_EE_column_major": tool.reshape(-1, order="F").tolist(),
        "payload_configuration": payload,
        "segments": segments, "gripper_parameters": gripper,
        "operator_gates": [
            {"at": "home", "check": "Empty gripper; then open before approach"},
            {"at": "grasp", "check": "Grasp command succeeded and measured is_grasped/width agree"},
            {"at": "proof_lift", "check": "Bottle actually lifted, no slip/deformation/cable contact"},
            {"at": "place", "check": "Bottle supported and stable before opening; prevent rolling if horizontal"},
        ],
        "onsite_review_pending": [key for key in REVIEW_KEYS if review.get(key) is not True],
        "limitations": [
            "EE-box checks do not validate full-arm kinematics or collision clearance",
            "Gripper and speed limits are first-trial limits, not calibrated deployment parameters",
            "Payload, real-time scheduling, network loss and controlled-stop acceptance remain separate",
        ],
    }


def init_config(args):
    if args.config.exists():
        raise ValueError(f"Configuration already exists: {args.config}")
    config = json.loads((ROOT / "configs/fr3_bottle/task.example.json").read_text())
    write_json(args.config, config)
    print(args.config)
    return 0


def teach(args):
    config = json.loads(args.config.read_text())
    result = run_native(args.native_dir / "fr3_read_state", ["--arm"])
    if not result["ok"]:
        raise ValueError(f"Read-only arm state failed: {result}")
    arm = result["data"]["arm"]
    if arm["has_errors"] or arm["robot_mode"] != 1 or np.max(np.abs(arm["dq"])) > 0.01:
        raise ValueError("Teach only while the robot is idle, stationary and without errors")
    transform(arm["O_T_EE"], "O_T_EE")
    transform(arm["F_T_EE"], "F_T_EE")
    payload = payload_snapshot(arm, args.name)
    if args.name in config["waypoints"] and not args.replace:
        raise ValueError("Waypoint already exists; use --replace to deliberately record it again")
    config["waypoints"][args.name] = {
        "captured_utc": utc_now(), "host_received_unix_ns": arm["host_received_unix_ns"],
        "robot_time_ms": arm["robot_time_ms"], "O_T_EE_column_major": arm["O_T_EE"],
        "F_T_EE_column_major": arm["F_T_EE"], "q_rad": arm["q"],
        **payload,
    }
    # Any newly recorded point invalidates the preceding onsite path review.
    config["onsite_review"] = {key: False for key in REVIEW_KEYS}
    directory = new_run("teach")
    write_json(directory / "state.json", result)
    write_json(args.config, config)
    print(json.dumps({"waypoint": args.name, "config": str(args.config),
                      "state": str(directory / "state.json"), "motion_sent": False}, indent=2))
    return 0


def plan(args):
    contents = args.config.read_bytes()
    result = prepare_plan(json.loads(contents))
    result["config_sha256"] = hashlib.sha256(contents).hexdigest()
    directory = new_run("plan")
    write_json(directory / "plan.json", result)
    print(json.dumps({"plan": str(directory / "plan.json"),
                      "onsite_review_pending": result["onsite_review_pending"],
                      "motion_sent": False}, indent=2))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-dir", type=Path, default=DEFAULT_NATIVE)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("preflight")
    camera = subparsers.add_parser("capture")
    camera.add_argument("--serial")
    camera.add_argument("--frames", type=int, choices=range(2, 901), default=60, metavar="2..900")
    zed = subparsers.add_parser("zed-capture")
    zed.add_argument("--list", action="store_true")
    zed.add_argument("--serial")
    zed.add_argument("--frames", type=int, choices=range(2, 901), default=60, metavar="2..900")
    subparsers.add_parser("init")
    record = subparsers.add_parser("teach")
    record.add_argument("--name", choices=WAYPOINT_NAMES, required=True)
    record.add_argument("--replace", action="store_true")
    subparsers.add_parser("plan")
    subparsers.add_parser("status")
    rt = subparsers.add_parser("rt-check")
    rt.add_argument("--cpu", type=int, required=True)
    rt.add_argument("--duration", type=int, choices=range(2, 3601), default=30, metavar="2..3600")
    rt.add_argument("--max-latency-us", type=int, choices=range(1, 1000), default=100, metavar="1..999")
    rt.add_argument("--load-label", default="baseline", help="Label observed load; does not generate load")
    args = parser.parse_args()
    try:
        return {"preflight": preflight, "capture": capture, "init": init_config,
                "teach": teach, "plan": plan, "status": status, "rt-check": rt_check,
                "zed-capture": zed_capture}[args.command](args)
    except (ValueError, KeyError, OSError, TypeError) as error:
        print(f"fr3_bottle: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
