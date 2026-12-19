"""A paired simulation diagnostic. The frozen actors were not trained as residuals."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from rokae_force import sim
from rokae_force.data import contract, state
from rokae_force.learning import Policy
from visual_baseline import action


LIMIT = np.array([0.0008] * 3 + [0.0002] * 3)
GAIN = np.array([0.000075] * 3 + [0.0002] * 3)
HORIZON = 40


def stage(arm, weights, policy, rng, changes):
    # A fresh observation origin at handoff, without any physical reset.
    origin = arm.read()
    for step in range(HORIZON + 1):
        if arm.failed():
            return arm.failure_reason, step
        obs, rgb = arm.read(), arm.image()
        try:
            proposal = action(rgb, obs["wrench"], arm.task, weights)
        except ValueError:
            return "no_detection", step
        if proposal is None:
            return ("success" if arm.success() else "premature"), step
        if step == HORIZON:
            return "timeout", step
        base = np.clip(proposal, -LIMIT, LIMIT)
        cmd = base
        if policy is not None:
            pair = {k: np.stack((origin[k], obs[k])) for k in ("pose", "velocity", "wrench")}
            observation = {"state": state(pair)[1:], "wrist": rgb[None]}
            correction = policy(observation, rng, deterministic=True) * GAIN
            cmd = np.clip(base + correction, -LIMIT, LIMIT)
            changes.append(cmd - base)
        arm.command(cmd)


def cycle(arm, seed, weights, policies, changes):
    arm.task = "insert"
    arm.reset(seed)
    rng = np.random.default_rng(seed)
    inserted, n = stage(arm, weights, policies.get("insert"), rng, changes)
    insert_peak = float(arm.peak_force)
    extracted, m = "not_started", 0
    # An early visual trigger still changes the visual supervisor's phase.
    if inserted in ("success", "premature"):
        arm.task = "extract"
        extracted, m = stage(arm, weights, policies.get("extract"), rng, changes)
    return dict(seed=seed, insert=inserted, extract=extracted,
                success=inserted == extracted == "success", insert_steps=n, extract_steps=m,
                steps=n + m, insert_peak_n=insert_peak, peak_n=float(arm.peak_force))


def summarize(rows, changes):
    peaks = [r["peak_n"] for r in rows]
    steps = [r["steps"] for r in rows]
    count = sum(r["success"] for r in rows)
    effects = np.abs(np.array(changes)) if changes else np.zeros((1, 6))
    return dict(
        insert=dict(Counter(r["insert"] for r in rows)),
        extract_after_insert=dict(Counter(r["extract"] for r in rows)),
        cycle_successes=count, cycle_success_rate=count / len(rows),
        cycle_steps_mean=float(np.mean(steps)),
        cycle_steps_mean_success=float(np.mean([r["steps"] for r in rows if r["success"]])) if count else None,
        cycle_peak_n_mean=float(np.mean(peaks)), cycle_peak_n_p95=float(np.percentile(peaks, 95)),
        cycle_peak_n_max=float(max(peaks)), actor_calls=len(changes),
        abs_action_change_after_clipping_mean_m_rad=effects.mean(0).tolist(),
        abs_action_change_after_clipping_max_m_rad=effects.max(0).tolist(),
    )


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def run(root, calibration, output, report):
    output.mkdir(exist_ok=True, parents=True)
    with np.load(calibration, allow_pickle=False) as ckpt:
        weights = ckpt["weights"]
    policies, actors = {}, {}
    for task in ("insert", "extract"):
        path = root / task / "rlpd" / "actor.msgpack"
        pi = Policy(path, contract(task, "sim"))
        if not pi.meta["use_force"] or pi.meta["method"] != "sac":
            raise ValueError("Expected a force-conditioned SAC actor")
        policies[task] = pi
        actors[task] = dict(sha256=digest(path), metadata=pi.meta)

    arm = sim.SimArm(compliant=True, monitor_ms=1)
    seeds = range(20000, 20100)
    scores = {}
    traces = {}
    for method, actors_in_loop in (("visual_reference", {}), ("visual_plus_bounded_actor", policies)):
        changes = []
        rows = [cycle(arm, seed, weights, actors_in_loop, changes) for seed in seeds]
        scores[method] = summarize(rows, changes)
        traces[method] = rows
        print(method, scores[method], flush=True)
    arm.close()
    differences = [b["peak_n"] - a["peak_n"] for a, b in zip(*traces.values())]
    paired = dict(cycle_peak_difference_mean_n=float(np.mean(differences)),
                  lower=sum(x < 0 for x in differences), higher=sum(x > 0 for x in differences),
                  equal=sum(x == 0 for x in differences))
    trace_path = output / "paired-trials.json"
    trace_path.write_text(json.dumps(traces, indent=2, allow_nan=False) + "\n")
    code = Path(__file__)
    files = [code, code.with_name("visual_baseline.py"), Path(sim.__file__),
             Path(sim.__file__).with_name("ar5_contact.xml"), calibration, trace_path]
    metrics = dict(
        scope="SIM only. Frozen ordinary SAC actions added to a trained visual servo; no residual training.",
        seeds_inclusive=[seeds.start, seeds.stop - 1], horizon_per_stage=HORIZON,
        action_bounds_m_rad=LIMIT.tolist(), residual_gain_m_rad=GAIN.tolist(),
        timing="10 Hz nominal policy; 1 ms peak monitoring; no reset between insert and extract",
        termination="The visual estimate alone changes phase. Geometric checks only score endpoints.",
        actors=actors, sha256={p.name: digest(p) for p in files}, results=scores,
        paired_actor_minus_reference=paired,
    )
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/validation/sim"))
    parser.add_argument("--calibration", type=Path, default=Path("runs/visual-baseline/visual-calibration.npz"))
    parser.add_argument("--output", type=Path, default=Path("runs/visual-residual"))
    parser.add_argument("--report", type=Path, default=Path("runs/visual-residual/summary.json"))
    args = parser.parse_args()
    run(args.root, args.calibration, args.output, args.report)
