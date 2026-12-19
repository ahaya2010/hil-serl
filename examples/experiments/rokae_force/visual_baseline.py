"""Simulation-only supervised wrist calibration and force-aware visual servo."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import combinations_with_replacement
import json
from pathlib import Path

import cv2
import mujoco
import numpy as np

from rokae_force import sim

# Cubic design matrix over three scaled image coordinates and the intercept.
MONOMIALS = np.array(list(combinations_with_replacement(range(4), 3)))
MAX_STEPS = 28
MODES = ("visual_force", "visual_only", "axial_force")


def features(rgb):
    """Subpixel outer panel edges and central socket rim in the schematic RGB."""
    # The two sides are unoccluded even when the connector covers the middle.
    profile = (rgb[:, :30, 0].mean(1) + rgb[:, -30:, 0].mean(1)) / 2
    bg = profile[:6].mean()
    bright = np.flatnonzero(profile > bg * 1.75)
    if not len(bright):
        raise ValueError("Fixture not visible")
    top, bottom = bright[[0, -1]]
    level = profile[top + 3:top + 7].mean()
    alpha = np.clip((profile - bg) / (level - bg), 0, 1)
    top = top + 3 - alpha[top - 2:top + 3].sum()
    bottom = bottom - 2 + alpha[bottom - 2:bottom + 3].sum()
    center = (top + bottom) / 2
    height = bottom - top
    row = round(center - 0.18 * height)
    rim = rgb[row - 1:row + 2, :, 0].max(axis=0)
    pixels = np.flatnonzero(rim < 1.10 * level)
    left, right = pixels[pixels < 64], pixels[pixels >= 64]
    if not len(left) or not len(right) or right[0] - left[-1] < 30:
        raise ValueError("Central socket not visible")
    x = (left[-1] + right[0]) / 2
    inputs = np.array([1, (x - 64) / 8, (center - 53) / 30, (height - 53) / 10])
    return inputs[MONOMIALS].prod(axis=1)


def calibration(seed, count):
    """Generate calibration labels from static renders, never from evaluation."""
    arm = sim.SimArm()
    rng = np.random.default_rng(seed)
    labels = rng.uniform([-2.25, -2.25, -11.0], [2.25, 2.25, 7.0], (count, 3))
    rows = []
    for xyz in labels:
        # Camera-only calibration poses in mm, not contact demonstrations.
        arm.data.mocap_pos[0] = arm.data.site_xpos[0] + xyz * [0.001, -0.001, -0.001]
        arm._brightness = rng.uniform(0.9, 1.1)
        rows.append(features(arm.image()))
    arm.close()
    return np.stack(rows), labels


def fit(seed, count):
    train_x, train_y = calibration(seed, count)
    valid_x, valid_y = calibration(seed + 1, count // 4)
    weights = np.linalg.lstsq(train_x, train_y, rcond=1e-8)[0]
    stats = {"train_seed": seed, "validation_seed": seed + 1}
    for split, x, y in (("train", train_x, train_y), ("validation", valid_x, valid_y)):
        error = x @ weights - y
        stats[split] = dict(count=len(y),
                            rmse_mm=np.sqrt(np.mean(error**2, axis=0)).round(5).tolist(),
                            abs_p95_mm=np.percentile(abs(error), 95, axis=0).round(5).tolist())
    return weights, stats


def action(rgb, wrench, task, weights, mode="visual_force"):
    """No simulator handle, pose, hidden state, success flag or expert input."""
    xy_gap = features(rgb) @ weights
    xy, gap = xy_gap[:2], xy_gap[2]
    insertion = task == "insert"
    if (insertion and gap <= -9.4) or (not insertion and gap >= 4.45):
        return None
    lateral = xy.copy() if mode != "axial_force" else np.zeros(2)
    direction = 1 if insertion else -1
    speed = 1.35
    if insertion and gap > 0 and np.max(abs(lateral)) > 0.23:
        speed = np.clip(gap - 1.2, 0, 0.8)
    if mode != "visual_only":
        # Reduce axial speed with measured opposing load and unload side pressure.
        speed /= 1 + 0.9 * max(0, -wrench[2] * direction)
        lateral += np.clip(0.05 * wrench[:2], -0.15, 0.15)
    speed = min(speed, gap + 9.8 if insertion else 4.9 - gap)
    return np.array([*lateral, direction * speed, 0., 0., 0.]).clip(-2, 2) * 0.001


def run_stage(arm, weights, mode):
    # The policy terminates on its own estimate. Ground truth is scored once,
    # never used to select an action or announce the start of extraction.
    for step in range(MAX_STEPS + 1):
        if arm.failed():
            status = arm.failure_reason
            break
        try:
            delta = action(arm.image(), arm.read()["wrench"], arm.task, weights, mode)
        except ValueError:
            status = "no_detection"
            break
        if delta is None:
            status = "success" if arm.success() else "premature"
            break
        if step == MAX_STEPS:
            status = "timeout"
            break
        arm.command(delta)
    return status, step, float(arm.peak_force)


def trial(arm, weights, mode, seed):
    arm.task = "insert"
    arm.reset(seed)
    insertion = run_stage(arm, weights, mode)
    first, steps, peak = insertion
    if first in ("success", "premature"):
        # No reset or repositioning. Even a premature visual switch is scored.
        arm.task = "extract"
        second, n, peak = run_stage(arm, weights, mode)
        steps += n
        outcome = second if first == "success" else "premature_insert"
    else:
        outcome = first
    cycle = (outcome, steps, peak)
    arm.task = "extract"
    arm.reset(seed)
    standalone = run_stage(arm, weights, mode)
    return {"insert": insertion, "extract": standalone, "cycle": cycle}


def evaluate(args):
    mode, seeds, weights = args
    arm = sim.SimArm(compliant=True, monitor_ms=1)
    rows = [trial(arm, weights, mode, s) for s in seeds]
    arm.close()
    return rows


def summarize(rows):
    results = {}
    for phase in ("insert", "extract", "cycle"):
        status, steps, peaks = zip(*(item[phase] for item in rows))
        counts = Counter(status)
        success = np.array(steps)[np.array(status) == "success"]
        results[phase] = {
            "outcomes": dict(sorted(counts.items())),
            "success_rate": counts["success"] / len(rows),
            "steps_mean_all": round(float(np.mean(steps)), 3),
            "steps_mean_success": round(float(success.mean()), 3) if success.size else None,
            "peak_n_mean": round(float(np.mean(peaks)), 5),
            "peak_n_p95": round(float(np.percentile(peaks, 95)), 5),
            "peak_n_max": round(float(max(peaks)), 5),
        }
    return results


def run(args):
    args.root.mkdir(parents=True, exist_ok=True)
    path = args.root / "visual-calibration.npz"
    if not args.load:
        weights, stats = fit(args.train_seed, args.frames)
        np.savez(path, weights=weights, stats=np.array(json.dumps(stats)))
    with np.load(path, allow_pickle=False) as ckpt:
        weights, stats = ckpt["weights"], json.loads(str(ckpt["stats"]))
    seeds = range(args.first_seed, args.first_seed + args.count)
    if args.first_seed < 1000 or set(seeds) & {stats["train_seed"], stats["validation_seed"]}:
        raise ValueError("Held-out seeds must be >=1000 and separate from calibration")
    module = Path(sim.__file__)
    report = {
        "scope": "Schematic RGB inverse calibration and feedback control in MuJoCo only",
        "versions": {"numpy": np.__version__, "opencv": cv2.__version__, "mujoco": mujoco.__version__},
        "sha256": {p.name: sha256(p.read_bytes()).hexdigest()
                   for p in (Path(__file__), module, module.with_name("ar5_contact.xml"), path)},
        "calibration": stats,
        "weights_shape": list(weights.shape),
        "supervision": "Static simulated calibration labels, no expert trajectory or policy weights",
        "evaluation": {
            "trial_seeds_inclusive": [seeds[0], seeds[-1]],
            "trials_per_mode": args.count,
            "horizon_per_stage": MAX_STEPS,
            "policy_hz": 10,
            "peak_monitor_ms": 1,
            "common_compliance": True,
            "termination": "RGB depth estimate. Ground truth only scores endpoint after visual stop.",
            "cycle": "Same insertion, then extraction on same state without reset, no return-to-home.",
            "extract": "Separate randomized seated start, not the cycle's second stage.",
            "visual_only": "Remove high-level force terms; retain low-level compliance and caps.",
            "axial_force": "Remove visual lateral alignment; retain visual stop and force terms.",
        },
        "development_seed_0_visual_force": evaluate(("visual_force", [0], weights))[0],
        "held_out": {},
    }
    traces = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for mode, rows in zip(MODES, pool.map(evaluate, [(m, seeds, weights) for m in MODES])):
            report["held_out"][mode] = summarize(rows)
            traces[mode] = {str(seed): row for seed, row in zip(seeds, rows)}
    trace_file = args.root / "trials.json"
    trace_file.write_text(json.dumps(traces, sort_keys=True, indent=2, allow_nan=False) + "\n")
    report["sha256"][trace_file.name] = sha256(trace_file.read_bytes()).hexdigest()
    dest = args.report or args.root / "summary.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(dest)
    print(json.dumps(report["held_out"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/visual-baseline"))
    parser.add_argument("--report", type=Path)
    parser.add_argument("--load", action="store_true", help="evaluate saved calibration only")
    parser.add_argument("--train-seed", type=int, default=37)
    parser.add_argument("--frames", type=int, default=2048)
    parser.add_argument("--first-seed", type=int, default=10000)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.count < 1 or args.workers < 1 or args.frames < 100:
        parser.error("Use positive trials, workers and at least 100 calibration frames")
    run(args)
