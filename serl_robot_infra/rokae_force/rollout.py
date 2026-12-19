"""Episode collection, operator arbitration and independent simulation evaluation."""
import time

import numpy as np

from .data import contract
from .env import ConnectorEnv
from .safety import goal_region, motion_block


def make_meta(task, backend, kind, calibration=None, **extra):
    return dict(task=task, backend=backend, kind=kind,
                contract=contract(task, backend, calibration), **extra)


def simulate(root, task, kind, seed, *, policy=None, classifier=None, horizon=40,
             intervention=0.0, use_force=True, save=True, version=0):
    from .sim import SimArm

    rng = np.random.default_rng(seed)
    meta = make_meta(task, "sim", kind, seed=seed, version=version,
                     use_force=use_force, reward="classifier" if classifier else "geometry")
    arm = SimArm(task=task)
    env = ConnectorEnv(arm, meta, horizon=horizon, classifier=classifier)
    obs, _ = env.reset(seed=seed)
    outcome = "timeout"
    for step in range(horizon):
        override = None
        if kind in ("labels", "demo"):
            override = arm.expert()
            if kind == "labels" and seed % 4 == 3:
                # Hard negatives: misalignment / incomplete extraction.
                override = np.array([0, 0, 0.8 if task == "insert" else 0, 0, 0, 0])
            proposed = np.zeros(6, np.float32)
        else:
            proposed = policy(obs, rng, kind == "eval")
            if kind == "online" and intervention > 0:
                teacher = arm.expert()
                if np.max(np.abs(teacher - proposed)) > 0.35 and rng.random() < intervention:
                    override = teacher
        obs, _, done, truncated, info = env.step(proposed, override=override, source="expert")
        if done:
            outcome = "success" if info["succeed"] else "failure"
            break
        if truncated or (kind == "labels" and seed % 4 == 3 and step >= 11):
            break
    env.close()
    e = env.episode
    success = bool(arm.success())
    if save:
        e.save(root, arm, outcome)
    return dict(seed=seed, success=success, reward_success=outcome == "success",
                steps=len(e.actions), peak_n=float(arm.peak_force), failed=bool(arm.failed()),
                intervention_steps=sum(s == "expert" for s in e.sources))


def summary(rows):
    total = sum(r["steps"] for r in rows)
    peaks = [r["peak_n"] for r in rows]
    return dict(episodes=len(rows), successes=sum(r["success"] for r in rows),
                failures_latched=sum(r["failed"] for r in rows),
                mean_steps=total / len(rows), p95_peak_n=float(np.percentile(peaks, 95)),
                max_peak_n=max(peaks), intervention_fraction=sum(r["intervention_steps"] for r in rows) / total,
                reward_false_positives=sum(r["reward_success"] and not r["success"] for r in rows),
                reward_false_negatives=sum(not r["reward_success"] and r["success"] for r in rows))


def autonomous(sources, meta):
    # An initial readiness hold is not an intervention. Later holds are.
    sources = list(sources)
    return ("policy" in sources and "operator_label" not in meta
            and not meta.get("blocked") and "human" not in sources and "expert" not in sources
            and "hold" not in sources[sources.index("policy"):])


def live(root, task, kind, config, policy=None, classifier=None, version=0, horizon=100):
    from .hardware import Arm, _pose
    from .operator_io import Operator

    if kind in ("online", "eval") and (policy is None or classifier is None):
        raise ValueError("Online and evaluation need a real-domain policy and validated reward")
    seat = _pose(config["base_T_seated"])
    meta = make_meta(task, "real", kind, config, version=version, calibration_record=config,
                     reward="classifier" if classifier else "operator")
    arm = Arm(dict(config["arm"], base_T_seated=seat.tolist(), task=task))
    operator = Operator(task=task)
    # Bootstrap the online pool under manual control. Never hand back to random weights.
    operator.policy_enabled = policy is not None and version > 0
    seat_inverse = np.linalg.inv(seat)
    if policy:
        meta["actor_sha256"] = policy.digest
    if classifier:
        meta["classifier_sha256"] = classifier.digest
    env = ConnectorEnv(arm, meta, operator=operator, classifier=classifier, seat=seat, horizon=horizon)
    rng = np.random.default_rng()
    outcome = "timeout"
    try:
        try:
            obs, _ = env.reset()
            for _ in range(horizon):
                frame = env.episode.frames[-1]
                operator.wrench = frame["wrench"]
                operator.offset_mm = (seat_inverse @ frame["pose"])[:3, 3] * 1000
                proposed = np.zeros(6, np.float32) if policy is None else policy(obs, rng, kind == "eval")
                override, key = operator.poll(obs["wrist"][0])
                if key == "x":
                    raise InterruptedError("Operator aborted")
                if key in ("y", "f"):
                    if not any(s != "hold" for s in env.episode.sources):
                        raise InterruptedError("No action before label")
                    if key == "y":
                        if not goal_region(env.episode.frames[-1]["pose"], seat, task):
                            raise ValueError("Success label outside calibrated target")
                    outcome = "success" if key == "y" else "failure"
                    env.episode.meta["operator_label"] = key
                    break
                if not operator.policy_enabled and override is None:
                    raise InterruptedError("No policy available for handback")
                source = "hold" if operator.holding else "human"
                requested = proposed if override is None else override
                reason = motion_block(frame, seat, requested, config["arm"])
                if reason:
                    operator.holding = True
                    env.episode.meta.setdefault("blocked", []).append({
                        "step": len(env.episode.actions), "reason": reason,
                        "requested": requested.tolist()})
                    print("HOLD - " + reason, flush=True)
                    override, source = np.zeros(6, np.float32), "hold"
                obs, _, done, truncated, info = env.step(proposed, override=override, source=source)
                if done:
                    outcome = "success" if info["succeed"] else "failure"
                    break
                if truncated:
                    break
        finally:
            env.close()
    except BaseException as exc:
        env.episode.fault(root, arm, f"{time.time_ns()}.npz", type(exc).__name__ + ": " + str(exc))
        raise
    path = env.episode.save(root, arm, outcome)
    return dict(path=str(path), outcome=outcome, steps=len(env.episode.actions),
                autonomous_success=outcome == "success" and autonomous(env.episode.sources, env.episode.meta),
                human_steps=env.episode.sources.count("human"), hold_steps=env.episode.sources.count("hold"))


def simulated_cycle(phases, seed, horizon):
    """Deterministic evaluation with geometry scoring and no inter-stage reset."""
    from .sim import SimArm

    arm = SimArm(task="insert")
    rng = np.random.default_rng([seed, 1])
    results = {}
    try:
        for task in ("insert", "extract"):
            root, policy, _ = phases[task]
            meta = make_meta(task, "sim", "eval", seed=seed, version=policy.meta["step"],
                             cycle=True, reward="geometry", use_force=policy.meta["use_force"])
            env = ConnectorEnv(arm, meta, horizon=horizon)
            obs, _ = env.reset(seed=seed, options={"continue_from_insert": task == "extract"})
            while True:
                obs, _, done, timeout, info = env.step(policy(obs, rng, True))
                if done or timeout:
                    break
            ok = info["succeed"]
            result = "success" if ok else "timeout" if timeout else "failure"
            env.episode.save(root, arm, result)
            results[task] = dict(success=ok, steps=len(env.episode.actions), peak_n=float(arm.peak_force))
            if not ok:
                break
    finally:
        arm.close()
    return results
