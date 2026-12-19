"""Exercise live-scale actions and pre-dispatch guards on the simulated fixture only."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from rokae_force.cli import write_json
from rokae_force.data import LIVE_SCALE, contract, state
from rokae_force.learning import Policy
from rokae_force.reward import load_reward
from rokae_force.safety import goal_region, motion_block
from rokae_force.sim import SimArm

LIMITS = dict(max_force_n=10.0, max_torque_nm=1.0)
HORIZON = 60


def stage(arm, seat, policy, classifier, rng):
    origin = arm.read()
    for i in range(HORIZON):
        sample = arm.read()
        frame = arm.image()[None]
        if policy is None:
            # A calibration-dependent straight-line reference, not a learned action.
            local = np.linalg.inv(seat) @ sample["pose"]
            delta = -local[:3, 3]
            delta[2] = min(delta[2] - 0.00045, 0.00075) if arm.task == "insert" else -0.00075
            if np.linalg.norm(delta[:2]) > 0.00025:
                delta[2] = 0
            cmd = np.r_[local[:3, :3].T @ delta, np.zeros(3)] / LIVE_SCALE
            cmd = np.clip(cmd, -1, 1)
        else:
            pair = {k: np.stack([origin[k], sample[k]]) for k in ("pose", "velocity", "wrench")}
            cmd = policy(dict(wrist=frame, state=state(pair)[1:]), rng, deterministic=True)
        reason = motion_block(sample, seat, cmd, LIMITS)
        if reason:
            return reason, i
        arm.command(cmd * LIVE_SCALE)
        next_sample = arm.read()
        if (arm.failed() or arm.peak_force >= LIMITS["max_force_n"]
                or np.linalg.norm(next_sample["wrench"][3:]) >= LIMITS["max_torque_nm"]):
            return "physical limit", i + 1
        if (goal_region(next_sample["pose"], seat, arm.task)
                and classifier(arm.image()[None]) > 0.85):
            return ("success" if arm.success() else "false success"), i + 1
    return "timeout", HORIZON


def run(root, out, count):
    out.mkdir(parents=True, exist_ok=True)
    policies, classifiers = {}, {}
    for task in ("insert", "extract"):
        key = contract(task, "sim")
        path = root / "sim" / task
        policies[task] = Policy(path / "rlpd" / "actor.msgpack", key)
        classifiers[task] = load_reward(path, key, require_qualified=False)
    arm = SimArm()
    report = dict(
        scope="Simulation stress test. No SDK. Unqualified simulated reward allowed here only.",
        procedure="Models trained on 2 mm actions tested at live 0.8 mm input scale, without retraining. "
                  "Arm seat taught at 10 mm with uniform XY calibration error on each axis. "
                  "Stop at first blocked command. Use classifier AND calibrated pose for termination. "
                  "Geometric truth only scores the terminal state. Never reset between phases.",
        seeds=[31000, 31000 + count - 1], horizon=HORIZON, limits=LIMITS, cases=[])
    for mode, error_mm in [("rlpd", 0.1), ("calibrated_reference", 0.1), ("calibrated_reference", 0.5)]:
        trials = []
        for seed in range(31000, 31000 + count):
            arm.task = "insert"
            arm.reset(seed)
            rng = np.random.default_rng([seed, 17])
            seat = np.eye(4)
            seat[:3, :3] = np.diag([1., -1., -1.])
            seat[:3, 3] = arm.data.mocap_pos[0] + np.r_[rng.uniform(-error_mm, error_mm, 2), -10] * 0.001
            row = dict(seed=seed, extract="not started")
            for task in ("insert", "extract"):
                arm.task = task
                start = "extract" if task == "insert" else "insert"
                if not goal_region(arm.read()["pose"], seat, start, starting=True):
                    row[task] = "invalid start"
                    break
                actor = policies[task] if mode == "rlpd" else None
                result, steps = stage(arm, seat, actor, classifiers[task], rng)
                row[task], row[task + "_steps"] = result, steps
                if result != "success":
                    break
            row["peak_n"] = float(arm.peak_force)
            trials.append(row)
        peaks = [r["peak_n"] for r in trials]
        case = dict(method=mode, offset_per_axis_mm=error_mm, trials=count,
                    insert=dict(Counter(r["insert"] for r in trials)),
                    extract=dict(Counter(r["extract"] for r in trials)),
                    peak_mean_n=float(np.mean(peaks)), peak_max_n=max(peaks))
        report["cases"].append(case)
        write_json(out / f"{mode}-{error_mm}.json", trials)
        print(case, flush=True)
    write_json(out / "summary.json", report)
    arm.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/validation"))
    parser.add_argument("--out", type=Path, default=Path("runs/rehearsal-heldout"))
    parser.add_argument("--count", type=int, default=100)
    args = parser.parse_args()
    run(args.root, args.out, args.count)
