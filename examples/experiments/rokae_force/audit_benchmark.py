"""Verify the saved simulated benchmark, including replay and force sensitivity.

Run after benchmark.py has completed both tasks. Reuses evaluation records,
does not replay the robot or update any model.
"""

import argparse
import hashlib
import json
from pathlib import Path

from flax import serialization
import jax
import numpy as np

from rokae_force.cli import audit, write_json
from rokae_force.data import contract, load
from rokae_force.learning import Policy, read_model
from rokae_force.rollout import summary


PROBE_SEED = 2000
VARIANTS = {"rlpd", "replay_force", "replay_no_force", "bc"}


def check_splits(root, reward, eval_seeds):
    """Check exact label membership and unique scenario seeds across pools."""
    train = reward["train_episodes"]
    heldout = reward["heldout_episodes"]
    names = {p.name for p in (root / "labels").glob("*.npz")}
    if not train or not heldout or set(train + heldout) != names or len(train + heldout) != len(names):
        raise ValueError(f"Overlapping, missing or duplicate reward episodes in {root}")
    used = set(eval_seeds)
    probe = None
    for kind in ("labels", "demo", "online"):
        for path in (root / kind).glob("*.npz"):
            with np.load(path, allow_pickle=False) as data:
                seed = json.loads(str(data["meta"]))["seed"]
            if seed in used:
                raise ValueError(f"Repeated simulation seed {seed} at {path}")
            used.add(seed)
            if kind == "demo" and seed == PROBE_SEED:
                probe = path
    if probe is None:
        raise ValueError(f"Missing benchmark demonstration with seed {PROBE_SEED}")
    return dict(train=len(train), heldout=len(heldout)), probe


def check_checkpoint(folder, expected, steps):
    """Compare every parameter leaf, not just the published step counter."""
    learner, raw = read_model(folder / "learner.msgpack", expected, "learner")
    saved = serialization.msgpack_restore(raw)
    path = folder / "actor.msgpack"
    actor, payload = read_model(path, expected, "actor")
    method = "bc" if folder.name == "bc" else "sac"
    if (any(actor[k] != learner[k] for k in ("step", "method", "seed", "use_force", "batch"))
            or actor["step"] != steps or actor["method"] != method
            or actor["use_force"] != (folder.name != "replay_no_force")):
        raise ValueError(f"Wrong publication, step or ablation in {folder}")
    published, tree = jax.tree_util.tree_flatten(serialization.msgpack_restore(payload))
    restored, other = jax.tree_util.tree_flatten(saved["params"])
    if tree != other or any(a.dtype != b.dtype or not np.array_equal(a, b)
                            for a, b in zip(published, restored)):
        raise ValueError(f"Actor and learner parameters differ in {folder}")
    updates = int(saved["step"])
    if updates != (steps if method == "bc" else 2 * steps):
        raise ValueError(f"Unexpected optimizer update count in {folder}")
    return dict(step=steps, optimizer_steps=updates, published_equals_learner=True,
                actor_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def force_probe(policy, demo, expected):
    """Zero only six normalized wrench features, keeping the Q action fixed."""
    meta, data = load(demo, expected)
    if meta["outcome"] != "success":
        raise ValueError("Force probe requires a successful demonstration")
    norms = np.linalg.norm(data["wrench"][:, :3], axis=1)
    index = int(norms.argmax())
    full = dict(wrist=data["rgb"][index:index + 1], state=data["state"][index:index + 1])
    masked = dict(wrist=full["wrist"], state=full["state"].copy())
    masked["state"][..., -6:] = 0
    actions, values = [], []
    for observation in (full, masked):
        actions.append(policy(observation, np.random.default_rng(0), deterministic=True))
        batch = {k: v[None] for k, v in observation.items()}
        values.append(np.asarray(policy.agent.forward_critic(
            batch, actions[0][None], rng=None, train=False)))
    da = float(np.max(np.abs(actions[0] - actions[1])))
    dq = float(np.max(np.abs(values[0] - values[1])))
    if not np.isfinite([da, dq]).all() or min(da, dq) <= 0:
        raise ValueError(f"No finite actor/critic response to wrench masking for {demo}")
    return dict(demo_seed=meta["seed"], frame_index=index, peak_n=float(norms[index]),
                action_max_diff=da, critic_max_diff=dq)


def audit_task(root, task):
    expected = contract(task, "sim")
    metrics = json.loads((root / "report.json").read_text())
    reward = json.loads((root / "reward.json").read_text())
    # Per-frame review annotations may have been exported after training.
    # All original classifier counts and trial identities must still agree.
    original = metrics["reward_metrics"]
    recorded = reward["metrics"]
    if (metrics["task"] != task or reward["contract"] != expected
            or any(recorded[k] != v for k, v in original.items())
            or set(recorded) - set(original) - {"review_frames"}
            or reward["qualified"] != metrics["qualified"] or set(metrics["models"]) != VARIANTS):
        raise ValueError(f"Incomplete or inconsistent simulation results in {root}")
    metrics["reward_metrics"] = recorded
    seeds = list(range(10000, 10000 + metrics["trials"]))
    metrics["label_split"], demo = check_splits(root, reward, seeds)
    metrics["replay_audit"] = audit(root, expected)
    metrics["evaluation_seed_range"] = [seeds[0], seeds[-1]]
    for variant, result in metrics["models"].items():
        folder = root / variant
        rows = json.loads((folder / "eval.json").read_text())
        if [r["seed"] for r in rows] != seeds or summary(rows) != result:
            raise ValueError(f"Evaluation seeds or metrics differ in {folder}")
        result.update(check_checkpoint(folder, expected, 1000 if variant == "bc" else metrics["steps"]))
        result["mean_peak_n"] = float(np.mean([r["peak_n"] for r in rows]))
        result["timeout"] = sum(not r["failed"] and not r["success"] for r in rows)
    policy = Policy(root / "rlpd" / "actor.msgpack", expected)
    metrics["force_probe"] = force_probe(policy, demo, expected)
    print(task, metrics["force_probe"], flush=True)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/validation"))
    parser.add_argument("--out", type=Path, default=Path("docs/reports/rokae-learning.json"))
    args = parser.parse_args()
    report = {task: audit_task(args.root / "sim" / task, task) for task in ("insert", "extract")}
    write_json(args.out, report)
