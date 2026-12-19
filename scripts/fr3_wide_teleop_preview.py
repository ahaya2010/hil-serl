#!/usr/bin/env python3
"""Workspace and SpaceMouse target preview. Never sends robot commands."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "serl_robot_infra"))
from usb_insertion.mouse import MouseGate, MouseSample, SpaceMouseInput


def vector(value, size):
    result = np.asarray(value, dtype=float)
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError(f"Expected {size} finite values")
    return result


def make_config(center, source):
    center = vector(center, 3)
    return {
        "schema": "fr3-wide-preview-v1",
        "preview_only": True,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "frame": "robot_base",
        "center_source": source,
        "fixed_center_m": center.tolist(),
        "workspace_low": (center - 0.4).tolist(),
        "workspace_high": (center + 0.4).tolist(),
        "input": {"translation_gain": 1.0, "rotation_gain": 1.0,
                  "deadzone": 0.08, "exponent": 1.5},
        "preview_linear_speed_m_s": 0.05,
        "preview_angular_speed_rad_s": 0.05,
        "note": "Virtual targets only; not an executable robot limits file.",
    }


def validate(config):
    if (config.get("schema") != "fr3-wide-preview-v1"
            or config.get("preview_only") is not True
            or config.get("frame") != "robot_base"):
        raise ValueError("Only base-frame preview configurations are supported")
    center = vector(config["fixed_center_m"], 3)
    low = vector(config["workspace_low"], 3)
    high = vector(config["workspace_high"], 3)
    if np.any(low >= high) or np.any(center < low) or np.any(center > high):
        raise ValueError("Fixed center must lie within nonempty workspace")
    controls = config["input"]
    for key in ("translation_gain", "rotation_gain", "exponent"):
        value = controls[key]
        if not np.isfinite(value) or not 0 < value <= 10:
            raise ValueError(f"Invalid input {key}")
    if not np.isfinite(controls["deadzone"]) or not 0 <= controls["deadzone"] < 1:
        raise ValueError("Deadzone must be in [0, 1)")
    for key in ("preview_linear_speed_m_s", "preview_angular_speed_rad_s"):
        if not np.isfinite(config[key]) or not 0 < config[key] <= 1:
            raise ValueError(f"Invalid {key}")


def map_input(action, settings, mode):
    action = np.clip(vector(action, 6), -1, 1)
    deadzone = settings["deadzone"]
    magnitude = np.maximum(np.abs(action) - deadzone, 0) / (1 - deadzone)
    result = np.sign(action) * magnitude ** settings["exponent"]
    for offset, gain in ((0, settings["translation_gain"]),
                         (3, settings["rotation_gain"])):
        group = result[offset:offset + 3] * gain
        result[offset:offset + 3] = group / max(1.0, np.linalg.norm(group))
    if mode == "translation":
        result[3:] = 0
    elif mode == "rotation":
        result[:3] = 0
    elif mode != "all":
        raise ValueError("Invalid input mode")
    return result


def advance(position, rotation, action, config, dt):
    """Integrate virtual base-frame targets; this is not a robot controller."""
    if not np.isfinite(dt) or not 0 < dt <= 0.1:
        raise ValueError("Preview timing gap; restart preview")
    candidate = position + action[:3] * config["preview_linear_speed_m_s"] * dt
    target = np.clip(candidate, config["workspace_low"], config["workspace_high"])
    rotvec = action[3:] * config["preview_angular_speed_rad_s"] * dt
    angle = np.linalg.norm(rotvec)
    if angle > 0:
        x, y, z = rotvec / angle
        skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        delta = np.eye(3) + np.sin(angle) * skew + (1 - np.cos(angle)) * (skew @ skew)
        rotation = delta @ rotation
    return target, rotation, bool(np.any(target != candidate))


def capture_center(acquisition):
    # This is the only robot access in this program. No control session is opened.
    import pylibfranka as franka

    host = os.environ.get("FR3_ROBOT_HOST")
    if not host:
        host = (ROOT / "configs/local/fr3_usb_host.txt").read_text().strip()
    tcp = np.asarray(json.loads(acquisition.read_text())["EE_T_TCP"], dtype=float)
    tcp = vector(tcp, 16).reshape(4, 4, order="F")
    if (not np.allclose(tcp[3], [0, 0, 0, 1])
            or not np.allclose(tcp[:3, :3].T @ tcp[:3, :3], np.eye(3))
            or not np.isclose(np.linalg.det(tcp[:3, :3]), 1)):
        raise ValueError("Invalid configured TCP transform")
    robot = franka.Robot(host, franka.RealtimeConfig.kIgnore)
    state = robot.read_once()
    pose = np.asarray(state.O_T_EE).reshape(4, 4, order="F") @ tcp
    return vector(pose[:3, 3], 3)


def preview(args, config):
    validate(config)
    if not np.isfinite(args.seconds) or not 0 < args.seconds <= 600:
        raise ValueError("Preview duration must be 0 < seconds <= 600")
    # Exclusive output creation prevents accidental replacement of prior logs.
    with args.output.open("x") as output:
        output.write(json.dumps({
            "type": "session", "simulated_input": args.simulate,
            "motion_enabled": False, "config": config,
            "orientation_reference": "virtual identity; not robot orientation",
        }) + "\n")
        output.flush()
        mouse = None
        count = 0
        reason = "duration"
        position = vector(config["fixed_center_m"], 3)
        rotation = np.eye(3)
        gate = MouseGate(deadzone=0)
        start = previous = time.monotonic()
        try:
            if not args.simulate:
                mouse = SpaceMouseInput()
            print("PREVIEW ONLY: 不控制机器人。左键使能；右键/Ctrl-C 结束。")
            while True:
                elapsed = count * 0.05 if args.simulate else time.monotonic() - start
                if elapsed >= args.seconds:
                    break
                now = time.monotonic()
                dt = 0.05 if args.simulate or count == 0 else now - previous
                previous = now
                stamp = time.monotonic_ns()
                if args.simulate:
                    axis = (int(elapsed) // 2) % 3
                    action = np.zeros(6)
                    action[axis] = 0.7 if int(elapsed) % 2 == 0 else -0.7
                    sample = MouseSample(action, (count > 0, False), stamp, stamp)
                else:
                    sample = mouse.poll()
                    stamp = time.monotonic_ns()
                raw, gated, input_reason = gate.select(sample, stamp)
                if input_reason in ("stop_button", "invalid_input_time", "stale_motion"):
                    reason = input_reason
                    break
                mapped = map_input(gated, config["input"], args.mode)
                position, rotation, limited = advance(position, rotation, mapped, config, dt)
                output.write(json.dumps({
                    "type": "step", "sequence": count, "monotonic_ns": stamp,
                    "raw_input": raw.tolist(), "mapped_input": mapped.tolist(),
                    "input_reason": input_reason,
                    "virtual_target_m": position.tolist(),
                    "virtual_rotation": rotation.tolist(),
                    "workspace_limited": limited, "sent_to_robot": False,
                }, allow_nan=False) + "\n")
                output.flush()
                if count % 20 == 0:
                    print(f"virtual XYZ={position.round(4)} boundary={limited}")
                count += 1
                if not args.simulate:
                    time.sleep(max(0, 0.05 - (time.monotonic() - now)))
        except KeyboardInterrupt:
            reason = "operator_interrupt"
        except Exception:
            reason = "error"
            raise
        finally:
            if mouse is not None:
                mouse.close()
            output.write(json.dumps({"type": "end", "reason": reason,
                                     "steps": count, "motion_enabled": False}) + "\n")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    init = sub.add_parser("init", help="Save a fixed workspace; never start motion")
    source = init.add_mutually_exclusive_group(required=True)
    source.add_argument("--from-robot", action="store_true")
    source.add_argument("--center", nargs=3, type=float, metavar=("X", "Y", "Z"))
    init.add_argument("--acquisition", type=Path,
                      default=ROOT / "configs/local/fr3_usb_free_space_acquisition.json")
    init.add_argument("--output", type=Path, required=True)
    run = sub.add_parser("preview", help="Virtual trajectory with simulated or real HID input")
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--simulate", action="store_true")
    run.add_argument("--seconds", type=float, default=30)
    run.add_argument("--mode", choices=("translation", "rotation", "all"), default="translation")
    args = parser.parse_args()
    if args.command == "init":
        center = capture_center(args.acquisition) if args.from_robot else args.center
        config = make_config(center, "read_only_robot_tcp" if args.from_robot else "offline")
        validate(config)
        with args.output.open("x") as output:
            json.dump(config, output, indent=2, allow_nan=False)
            output.write("\n")
        print(f"Saved PREVIEW ONLY workspace: {args.output}")
        return 0
    return preview(args, json.loads(args.config.read_text()))


if __name__ == "__main__":
    raise SystemExit(main())
