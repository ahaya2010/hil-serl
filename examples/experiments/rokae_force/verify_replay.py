"""Re-simulate recorded actions and compare all telemetry without modifying files."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from rokae_force.cli import write_json
from rokae_force.data import FIELDS, SCALE, TRACE, contract, load
from rokae_force.sim import SimArm


def verify(path):
    task = path.parent.parent.name
    meta, data = load(path, contract(task, "sim"))
    if meta["kind"] != path.parent.name or meta.get("cycle"):
        raise ValueError(f"Expected a single-stage trial in its original pool: {path}")
    arm = SimArm(seed=meta["seed"], task=task)
    indices = []
    for index in range(len(data["actions"]) + 1):
        if index:
            arm.command(data["actions"][index - 1] * SCALE)
        sample = arm.read()
        for name in FIELDS:
            np.testing.assert_allclose(sample[name], data[name][index], rtol=1e-9, atol=1e-10,
                                       err_msg=f"{path} frame {index} field {name}")
        np.testing.assert_array_equal(arm.image(), data["rgb"][index], err_msg=str(path))
        indices.append(len(arm.wrench_log) - 1)
    np.testing.assert_array_equal(np.searchsorted(data["trace_wrench_ns"], data["wrench_ns"]), indices)
    np.testing.assert_array_equal(data["trace_request_ns"], data["trace_wrench_ns"])
    for name, rows in zip(TRACE[1:], list(zip(*arm.wrench_log))[1:]):
        np.testing.assert_allclose(data["trace_" + name], np.asarray(rows), rtol=1e-9, atol=1e-10,
                                   err_msg=f"{path}: trace field {name}")
    predicted = meta["outcome"] == "success"
    actual = bool(arm.success())
    if meta["reward"] == "geometry" and predicted != actual:
        raise ValueError(f"Geometric score disagrees with trajectory: {path}")
    if arm.failed() != (meta["outcome"] == "failure"):
        raise ValueError(f"Fault outcome differs in replay: {path}")
    return dict(episodes=1, transitions=len(data["actions"]), samples=len(arm.wrench_log),
                expert_steps=int((data["source"] == "expert").sum()), true_successes=int(actual),
                false_positive_trials=int(predicted and not actual),
                false_negative_trials=int(not predicted and actual))


def run(root, workers):
    report = {}
    with ProcessPoolExecutor(workers) as pool:
        for task in ("insert", "extract"):
            report[task] = {}
            for kind in ("labels", "demo", "online"):
                paths = sorted((root / "sim" / task / kind).glob("*.npz"))
                if not paths:
                    raise FileNotFoundError(f"Empty {task}/{kind}")
                rows = list(pool.map(verify, paths))
                report[task][kind] = {k: sum(row[k] for row in rows) for k in rows[0]}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/validation"))
    parser.add_argument("--out", type=Path, default=Path("docs/reports/rokae-replay.json"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    result = run(args.root, args.workers)
    write_json(args.out, result)
    print(result)
