"""Mine false positives in early simulator rollouts. Evaluate later rollouts once."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np

from rokae_force.cli import write_json
from rokae_force.data import SCALE, atomic_write, contract, load
from rokae_force.reward import load_reward, train_reward
from rokae_force.sim import SimArm


def ground_truth(meta, data):
    arm = SimArm(seed=meta["seed"], task=meta["task"])
    labels = []
    for index, action in enumerate(data["actions"]):
        arm.command(action * SCALE)
        np.testing.assert_allclose(arm.read()["pose"], data["pose"][index + 1], atol=1e-9)
        labels.append(bool(arm.success()))
    return np.array(labels)


def run(root, task, out):
    key = contract(task, "sim")
    source, target = root / "sim" / task, out / "sim" / task
    if target.exists():
        raise FileExistsError("Use an empty experiment directory")
    shutil.copytree(source / "labels", target / "labels")
    later, mined = [], 0
    for path in sorted((source / "online").glob("*.npz")):
        meta, d = load(path, key)
        truth = ground_truth(meta, d)
        if meta["version"] >= 1000:
            later.append((truth, d["score"], d["rgb"][1:]))
        elif meta["outcome"] == "success" and not truth.any():
            # Keep only demonstrably negative trajectories. Original files are immutable.
            meta.update(kind="labels", outcome="failure", reward="geometry",
                        provenance="sim-replay-hard-negative")
            d.update(meta=np.array(json.dumps(meta, sort_keys=True)), score=np.full_like(d["score"], -1))
            atomic_write(target / "labels" / path.name, lambda f: np.savez_compressed(f, **d))
            mined += 1
    report = train_reward(target, key, steps=300, seed=0, batch_size=64)
    write_json(target / "reward.json", report)
    classify = load_reward(target, key, require_qualified=False)
    truth = np.concatenate([x[0] for x in later])
    before = np.concatenate([x[1] for x in later])
    after = np.array([classify(rgb[None]) for _, _, images in later for rgb in images])

    def score(values):
        positive = values > 0.85
        return dict(tp=int((positive & truth).sum()), fp=int((positive & ~truth).sum()),
                    tn=int((~positive & ~truth).sum()), fn=int((~positive & truth).sum()))

    result = dict(task=task, training_additions=mined, later_trials=len(later),
                  later_frames=len(truth), before=score(before), after=score(after))
    write_json(target / "transfer.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/validation"))
    parser.add_argument("--out", type=Path, default=Path("runs/negative-review"))
    args = parser.parse_args()
    results = [run(args.root, task, args.out) for task in ("insert", "extract")]
    write_json(args.out / "comparison.json", results)
    print(json.dumps(results, indent=2))
