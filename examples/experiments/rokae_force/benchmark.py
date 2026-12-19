"""Paired, non-hardware validation of the official HIL-SERL learning loop."""
import argparse
import json
from pathlib import Path

from rokae_force.data import contract
from rokae_force.learning import Policy, learn
from rokae_force.reward import load_reward, train_reward
from rokae_force.rollout import simulate, summary


def run(root, task, prepare=True, steps=2000, trials=100):
    path = Path(root) / "sim" / task
    key = contract(task, "sim")
    if prepare:
        if path.exists():
            raise FileExistsError("Use a fresh experiment directory")
        for kind, seed, count in [("labels", 1000, 220), ("demo", 2000, 50)]:
            for scenario in range(seed, seed + count):
                simulate(path, task, kind, scenario)
        report = train_reward(path, key, steps=300, batch_size=64)
        (path / "reward.json").write_text(json.dumps(report, indent=2))
    report = json.loads((path / "reward.json").read_text())
    classifier = load_reward(path, key, require_qualified=False)
    results = dict(task=task, reward_metrics=report["metrics"], qualified=report["qualified"],
                   steps=steps, trials=trials, seed=0, batch_size=64, models={}, online=[])
    policy = None

    def collect(model, step):
        nonlocal policy
        if step == steps:
            return
        if policy is None:
            policy = Policy(model, key)
        else:
            policy.refresh()
        rate = 0.95 - 0.65 * step / steps
        n = 20 if step == 0 else 8
        rows = [simulate(path, task, "online", 3000 + step + j, policy=policy, classifier=classifier,
                         intervention=rate, version=step) for j in range(n)]
        results["online"].append(dict(step=step, intervention_probability=rate, **summary(rows)))

    def evaluate(name):
        pi = Policy(path / name / "actor.msgpack", key)
        rows = [simulate(path, task, "eval", 10000 + j, policy=pi, save=False)
                for j in range(trials)]
        result = summary(rows)
        print(name, result, flush=True)
        results["models"][name] = result
        (path / name / "eval.json").write_text(json.dumps(rows, indent=2))
        (path / "report.json").write_text(json.dumps(results, indent=2))

    learn(path, key, path / "rlpd", steps=steps, batch=64, period=100,
          on_publish=collect, min_online=1)
    evaluate("rlpd")
    # Refit on identical collected transitions, initial weights and sample seeds
    # to isolate observation ablation from differences in exploration.
    for name, use_force in [("replay_force", True), ("replay_no_force", False)]:
        learn(path, key, path / name, steps=steps, batch=64, period=100, use_force=use_force)
        evaluate(name)
    learn(path, key, path / "bc", method="bc", batch=64, steps=1000, period=100)
    evaluate("bc")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["insert", "extract"])
    parser.add_argument("--root", default="runs/validation")
    parser.add_argument("--prepared", action="store_true")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--trials", type=int, default=100)
    args = parser.parse_args()
    run(args.root, args.task, not args.prepared, args.steps, args.trials)
