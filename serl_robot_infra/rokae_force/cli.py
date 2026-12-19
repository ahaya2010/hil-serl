"""Local CLI for the two independent ROKAE HIL-SERL skills."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from .data import atomic_write, contract, load
from .rollout import autonomous, live, simulate, summary


def real_config(path):
    from .hardware import _check_config, _inside, _pose
    from .operator_io import CROP, ISP

    config = json.loads(path.read_text())
    _check_config(config["arm"], live=False)
    seat = _pose(config["base_T_seated"])
    _inside(config["arm"], seat)
    clear = seat.copy()
    clear[:3, 3] -= 0.015 * clear[:3, 2]
    _inside(config["arm"], clear)
    serial = os.environ["LUOSHI_D405_LEFT_SERIAL"].strip()
    if not serial:
        raise ValueError("Missing left wrist identity")
    digest = hashlib.sha256(serial.encode()).hexdigest()
    if config.get("camera_serial_sha256", digest) != digest:
        raise ValueError("D405 differs from calibration")
    config["camera"] = dict(serial_sha256=digest,
                            crop=list(CROP), isp=ISP, format="640x480-RGB8-30")
    return config


def audit(root, expected):
    reports = {}
    for kind in ("labels", "demo", "online", "eval"):
        stats = dict(episodes=0, transitions=0, force_samples=0, human_steps=0,
                     successes=0, unassisted_policy_successes=0, peak_n=0, max_age_ms=0)
        for path in sorted((root / kind).glob("*.npz")):
            meta, d = load(path, expected)
            if meta["kind"] != kind:
                raise ValueError(f"Wrong pool for {path}")
            stats["episodes"] += 1
            stats["transitions"] += len(d["actions"])
            stats["force_samples"] += len(d["trace_wrench_ns"])
            stats["human_steps"] += int((d["source"] == "human").sum())
            ok = meta["outcome"] == "success"
            stats["successes"] += ok
            stats["unassisted_policy_successes"] += int(ok and autonomous(d["source"], meta))
            peak = np.linalg.norm(d["trace_wrench"][:, :3], axis=1).max()
            stats["peak_n"] = max(stats["peak_n"], float(peak))
            age = (d["time_ns"] - d["force_request_ns"]).max()
            stats["max_age_ms"] = max(stats["max_age_ms"], float(age) / 1e6)
        reports[kind] = stats
    if not sum(v["episodes"] for v in reports.values()):
        raise ValueError("No complete episodes found")
    reports["quarantined"] = len(list((root / "faults").glob("*.npz")))
    return reports


def write_json(path, data):
    atomic_write(path, lambda f: f.write((json.dumps(data, indent=2) + "\n").encode()))


def run(args):
    real = args.backend == "real"
    if not 0 <= args.intervention <= 1 or min(args.episodes, args.horizon) < 1:
        raise ValueError("Invalid intervention probability or episode length/count")
    if real and (args.no_force or args.geometry or args.intervention):
        raise ValueError("No force ablation, geometry rewards or scripted supervisor on hardware")
    config = real_config(args.config) if real else None
    task = args.task or "insert"
    root = args.root / args.backend / task
    key = contract(task, args.backend, config)
    output = root / args.run
    cmd = args.command
    if cmd == "audit":
        return audit(root, key)
    if cmd == "cycle":
        return cycle(args, config)
    if cmd == "review":
        from .reward import export_review
        return export_review(root, root / args.run / "reward-review")
    if cmd == "reward":
        from .reward import train_reward
        report = train_reward(root, key, steps=args.steps or 100, seed=args.seed,
                              batch_size=args.batch or 32)
        write_json(root / "reward.json", report)
        return report
    if cmd == "learn":
        from .learning import learn
        return learn(root, key, output, method=args.method, seed=args.seed,
                     updates_per_transition=args.updates_per_transition,
                     steps=args.steps or 1000, batch=args.batch or 256, period=args.period,
                     use_force=not args.no_force, resume=args.resume, wait=args.wait)

    kind = {"actor": "online", "eval": "eval"}.get(cmd, cmd)
    policy = classifier = None
    if kind in ("online", "eval"):
        from .learning import Policy
        from .reward import load_reward
        policy = Policy(output / "actor.msgpack", key, real=real)
        if kind == "online" and policy.meta["method"] != "sac":
            raise ValueError("Online actor requires SAC")
        if kind == "eval" and policy.meta["step"] == 0:
            raise ValueError("Untrained actor cannot be evaluated")
        if real or (kind == "online" and not args.geometry):
            classifier = load_reward(root, key, require_qualified=real)
    records = []
    for i in range(args.episodes):
        if i and kind == "online":
            policy.refresh()
        version = policy.meta["step"] if policy else 0
        if real:
            result = live(root, task, kind, config, policy, classifier, version, args.horizon)
        else:
            result = simulate(root, task, kind, args.seed + i, policy=policy, classifier=classifier,
                              horizon=args.horizon, intervention=args.intervention,
                              use_force=policy.meta["use_force"] if policy else True, version=version)
        print(json.dumps(result), flush=True)
        records.append(result)
    return dict(episodes=len(records), task=task) if real else summary(records)


def cycle(args, config):
    """Never start extraction after an unsuccessful, interrupted or manually labelled insert."""
    from .learning import Policy
    from .reward import load_reward
    from .rollout import simulated_cycle

    real = args.backend == "real"
    phases = {}
    for task in ("insert", "extract"):
        root = args.root / args.backend / task
        key = contract(task, args.backend, config)
        policy = Policy(root / args.run / "actor.msgpack", key, real=real)
        if not policy.meta["step"]:
            raise ValueError("Cycle requires trained policies")
        phases[task] = (root, policy, load_reward(root, key) if real else None)
    successes = 0
    for i in range(args.episodes):
        if real:
            result = {}
            for task, (root, policy, classifier) in phases.items():
                # Both policies are warm before starting. A new physical phase
                # independently requires centered input, S and an explicit R.
                record = live(root, task, "eval", config, policy, classifier,
                              policy.meta["step"], args.horizon)
                result[task] = record
                if not record["autonomous_success"]:
                    break
            ok = result.get("extract", {}).get("autonomous_success", False)
        else:
            result = simulated_cycle(phases, args.seed + i, args.horizon)
            ok = result.get("extract", {}).get("success", False)
        print(json.dumps(result), flush=True)
        successes += int(ok)
    return dict(cycles=args.episodes, autonomous_successes=successes)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["labels", "reward", "review", "demo", "learn", "actor", "eval", "cycle", "audit"])
    p.add_argument("--task", choices=["insert", "extract"])
    p.add_argument("--backend", choices=["sim", "real"], default="sim")
    p.add_argument("--config", type=Path, default=Path("configs/local/rokae.json"))
    p.add_argument("--root", type=Path, default=Path("runs/rokae"))
    p.add_argument("--run", default="rlpd", help="model directory name within the task")
    p.add_argument("--method", choices=["sac", "bc"], default="sac")
    p.add_argument("--episodes", type=int, default=1)
    p.add_argument("--horizon", type=int, default=100)
    p.add_argument("--seed", type=int)
    p.add_argument("--steps", type=int, help="target total update count when resuming")
    p.add_argument("--batch", type=int)
    p.add_argument("--period", type=int, default=50)
    p.add_argument("--wait", action="store_true", help="publish initial actor and wait for online data")
    p.add_argument("--updates-per-transition", type=float,
                   help="optionally pace the online learner by the number of new transitions")
    p.add_argument("--resume", action="store_true", help="restore full optimizer, step and PRNG state")
    p.add_argument("--no-force", action="store_true", help="sim learner input ablation")
    p.add_argument("--geometry", action="store_true", help="sim online reward from geometry")
    p.add_argument("--intervention", type=float, default=0, help="simulated supervisor probability")
    args = p.parse_args()
    if args.command == "cycle":
        if args.task:
            p.error("cycle runs insert then extract, omit --task")
    elif not args.task:
        p.error("--task is required for single-stage commands")
    if args.seed is None:
        args.seed = {"labels": 1000, "demo": 2000, "actor": 3000, "eval": 10000, "cycle": 20000}.get(args.command, 0)
    if Path(args.run).name != args.run or args.run in ("", "..", "."):
        p.error("--run must be a directory name")
    print(json.dumps(run(args), indent=2))


if __name__ == "__main__":
    main()
