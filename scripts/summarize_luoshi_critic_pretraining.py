#!/usr/bin/env python3
"""Validate and plot a completed expert-only critic diagnostic."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    root = args.run
    report = json.loads((root / "report.json").read_text())
    assert report["status"] == "completed"
    evaluations = report["critic_evaluation"]
    probes = report["unfreeze"]
    assert [r["step"] for r in evaluations] == [0, 500, 2000, 5000, 10000, 20000]
    assert len(probes) == 25
    assert all(r["actor_parameters_and_optimizer_unchanged"] for r in evaluations)
    initial_mse = evaluations[0]["validation"]["normalized_action_mse"]
    assert all(r["validation"]["normalized_action_mse"] == initial_mse for r in evaluations)
    audit = json.loads((root / "data-audit.json").read_text())
    assert sum(r["training"] for r in audit) == 67
    assert all(r["group"] == "demo_train" for r in audit if r["training"])
    checkpoint_count = 0
    for metadata_file in root.glob("*-checkpoints/step_*/metadata.json"):
        metadata = json.loads(metadata_file.read_text())
        assert metadata["diagnostic_only"] and not metadata["deployable"]
        digest = hashlib.sha256()
        with (metadata_file.parent / "state.msgpack").open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(block)
        assert digest.hexdigest() == metadata["state_sha256"]
        checkpoint_count += 1
    assert checkpoint_count == 11
    table = []
    for row in evaluations:
        online = [v for k, v in row["terminal"].items() if k.startswith("online_") and k.endswith("failure")]
        n = sum(v["n"] for v in online)
        assert n == 53
        last = next((v for v in probes if v["critic_pretrain_steps"] == row["step"] and v["actor_updates"] == 500), None)
        table.append(dict(
            critic_steps=row["step"],
            demo_train_success_q=row["terminal"]["demo_train_success"]["q_mean"],
            demo_validation_success_q=row["terminal"]["demo_validation_success"]["q_mean"],
            online_failure_q=sum(v["n"]*v["q_mean"] for v in online)/n,
            online_failure_mse=sum(v["n"]*v["mse"] for v in online)/n,
            sac30000_above_bc_live=row["ranking"]["live_policy"]["candidates"]["sac30000"]["above_bc"],
            bc_x4_above_bc_demo_validation=row["ranking"]["demo_validation"]["candidates"]["bc_x4"]["above_bc"],
            unfreeze_500_mse=None if last is None else last["validation"]["normalized_action_mse"],
            unfreeze_500_wrong_sign=None if last is None else last["validation"]["active_axis_sign_error"],
        ))
    assert all(np.isfinite([v for v in row.values() if v is not None]).all() for row in table)
    summary = dict(status="passed", initial_actor_mse=initial_mse, table=table,
                   expert_train_episodes=67, online_evaluation_episodes=109,
                   additional_live_probe_episodes=3, verified_checkpoint_hashes=checkpoint_count,
                   actor_and_optimizer_frozen=True, online_excluded_from_training=True)
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    steps = [r["critic_steps"] for r in table]
    for key, label in [("demo_train_success_q", "Expert train success (67)"),
                       ("demo_validation_success_q", "Expert validation success (10)"),
                       ("online_failure_q", "Online failure, evaluation only (53)")]:
        axes[0, 0].plot(steps, [r[key] for r in table], "o-", label=label)
    axes[0, 0].axhline(1, color="gray", linestyle="--")
    axes[0, 0].axhline(0, color="gray", linestyle=":")
    axes[0, 0].set(xlabel="Critic-only updates", ylabel="Mean Q for recorded terminal actions", title="Terminal calibration")
    axes[0, 0].legend(fontsize=8)
    for name, label in [("sac1000", "SAC1000"), ("sac30000", "SAC30000"), ("bc_x4", "BC x4")]:
        axes[0, 1].plot(steps, [r["ranking"]["live_policy"]["candidates"][name]["above_bc"]*100 for r in evaluations], "o-", label=label)
    axes[0, 1].set(xlabel="Critic-only updates", ylabel="Above BC on 188 live observations (%)", title="Fixed candidate Q ranking", ylim=(-3, 103))
    axes[0, 1].legend(fontsize=8)
    for pretrain in (500, 2000, 5000, 10000, 20000):
        rows = [r for r in probes if r["critic_pretrain_steps"] == pretrain]
        axes[1, 0].plot([0]+[r["actor_updates"] for r in rows], [initial_mse]+[r["validation"]["normalized_action_mse"] for r in rows], "o-", label=str(pretrain))
    axes[1, 0].set(xlabel="Actor updates after unfreezing", ylabel="Expert validation action MSE", title="Independent 500-update unfreeze probes")
    axes[1, 0].legend(title="Critic pretrain", fontsize=8)
    axes[1, 1].plot(steps, [r["online_failure_mse"] for r in table], "o-")
    axes[1, 1].set(xlabel="Critic-only updates", ylabel="Terminal Q MSE; true target 0", title="Unseen online failures")
    for ax in axes.flat:
        ax.grid(alpha=.25)
    fig.suptitle("Pure expert training; fixed BC5500 actor; online data used only for evaluation")
    fig.savefig(root / "critic-pretraining.png", dpi=160)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
