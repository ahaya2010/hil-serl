"""Paired MuJoCo controller probes. No neural policy or hardware is involved."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import itertools
import json
from pathlib import Path

import mujoco
import numpy as np

from rokae_force import sim


SCALE = np.array([0.002] * 3 + [0.01] * 3)
HORIZON = 25
SLOW_LIMIT = 0.0008


def disturbance(seed):
    """Two lateral command impulses, matched across all four conditions."""
    rng = np.random.default_rng([seed, 19])
    noise = np.zeros((HORIZON, 6))
    for step in (2, 5):
        angle = rng.uniform(0, 2 * np.pi)
        size = rng.uniform(0.0004, 0.0012)
        noise[step, :2] = size * np.array([np.cos(angle), np.sin(angle)])
    return noise


def trial(arm, seed, policy, disturbed, limit=SLOW_LIMIT):
    arm.reset(seed=seed)
    pulse = disturbance(seed) if disturbed else np.zeros((HORIZON, 6))
    axial = np.zeros(6)
    axial[2] = 0.002 if arm.task == "insert" else -0.002
    for i, noise in enumerate(pulse, start=1):
        command = axial if policy == "axial" else arm.expert() * SCALE
        if policy == "slow_supervisor":
            command[2] = np.clip(command[2], -limit, limit)
        arm.command(command + noise)
        if arm.success() or arm.failed():
            break
    result = "success" if arm.success() else arm.failure_reason or "timeout"
    return result, arm.peak_force, i


def summarize(results):
    outcomes, peaks, steps = zip(*results)
    counts = Counter(outcomes)
    successful = np.array(steps)[np.array(outcomes) == "success"]
    return {
        "counts": dict(sorted(counts.items())),
        "success_rate": counts["success"] / len(results),
        "peak_n_mean": round(float(np.mean(peaks)), 5),
        "peak_n_p95": round(float(np.percentile(peaks, 95)), 5),
        "peak_n_max": round(float(max(peaks)), 5),
        "mean_steps": round(float(np.mean(steps)), 3),
        "mean_steps_success": round(float(successful.mean()), 3) if successful.size else None,
    }


def paired_condition(args):
    task, disturbed, policy, interval, start_seed, count = args
    paired = []
    for enabled in (False, True):
        arm = sim.SimArm(task=task, compliant=enabled, monitor_ms=interval)
        results = [
            trial(arm, seed, policy, disturbed)
            for seed in range(start_seed, start_seed + count)
        ]
        paired.append(results)
    off, on = paired
    switches = Counter((a[0] == "success", b[0] == "success") for a, b in zip(off, on))
    peak_changes = [b[1] - a[1] for a, b in zip(off, on)]
    return {
        "task": task,
        "lateral_pulses": disturbed,
        "policy": policy,
        "feedback_off": summarize(off),
        "feedback_on": summarize(on),
        "success_gained": switches[False, True],
        "success_lost": switches[True, False],
        "mean_paired_peak_change_n": round(float(np.mean(peak_changes)), 5),
    }


def evaluate(start_seed, count, workers):
    module = Path(sim.__file__)
    arm = sim.SimArm()
    calibration = [
        {"limit_m": speed, **summarize([
            trial(arm, seed, "slow_supervisor", True, speed) for seed in range(20)
        ])}
        for speed in (0.0008, 0.001, 0.00125, 0.0015, 0.002)
    ]
    report = {
        "scope": "simulation-only geometric controllers, no learned policy",
        "mujoco": mujoco.__version__,
        "numpy": np.__version__,
        "sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (Path(__file__), module, module.with_name("ar5_contact.xml"))
        },
        "trials_per_condition": count,
        "horizon": HORIZON,
        "calibration_insert_disturbed_feedback_off_seeds_0_to_19": calibration,
        "slow_limit_m": SLOW_LIMIT,
    }
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for name, period, first in (("historical", 10, 100000), ("held_out", 1, start_seed)):
            policies = ["axial", "supervisor"]
            if name == "held_out":
                policies.append("slow_supervisor")
            cases = itertools.product(
                ("insert", "extract"), (False, True), policies, [period], [first], [count]
            )
            report[name] = {
                "first_seed": first,
                "peak_sample_interval_ms": period,
                "conditions": list(pool.map(paired_condition, cases)),
            }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first-seed", type=int, default=101000)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.count < 1 or args.first_seed < 100000 + args.count:
        parser.error("Use a positive count and held-out seeds disjoint from historical seeds")
    text = json.dumps(evaluate(args.first_seed, args.count, args.workers), indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")
    else:
        print(text)
