#!/usr/bin/env python3
"""Compare frozen-data SAC runs differing in Gaussian std initialization/cap.

Read existing checkpoints and cached, hash-verified diagnostic observations.
No robot connection, training, deployment, or source dataset mutation.
"""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def std_label(std, cap=5.0, bc_weight=0.):
    if std == 0:
        return "zero noise / no entropy" + (f" + BC{bc_weight:g}" if bc_weight else "")
    return f"std={std:g}" + (f" (cap={cap:g})" if cap != 5.0 else "")


def checkpoint_rows(root):
    rows = []
    for path in sorted((root / "training/checkpoints").glob("step_*/metadata.json")):
        meta = read(path)
        digest = hashlib.sha256((path.parent / "state.msgpack").read_bytes()).hexdigest()
        assert digest == meta["state_sha256"], path
        v = meta["validation"]
        rows.append(dict(step=meta["step"], mse=v["normalized_action_mse"],
                         wrong_sign=v["active_axis_sign_error"],
                         terminal=v["terminal_diagnostic"]))
    return rows


def probe_models(baseline, experiment):
    from diagnose_luoshi_critic_pretraining import load_data, score
    from luoshi_env.model_inputs import transform_observation
    from luoshi_env.policies import create_agent
    from serl_launcher.utils.offline_training import restore_snapshot, tree_equal

    initial = "training/checkpoints/step_00000000"
    metadata = read(baseline / initial / "metadata.json")
    _, _, _, observations, candidates, names, info, _ = load_data(baseline, metadata)
    selected = np.array([i for i, row in enumerate(info)
                         if row["group"] in ("demo_validation", "live_policy") and not row["terminal"]])
    observations = {k: v[selected] for k, v in observations.items()}
    groups = np.array([info[i]["group"] for i in selected])
    bc = candidates[names.index("bc5500"), selected]
    old_large = candidates[names.index("sac30000"), selected]
    results, initial_states = [], []
    for root in (baseline, experiment):
        meta = read(root / initial / "metadata.json")
        deterministic = meta['model']['sac'].get('deterministic_ablation', False)
        label = std_label(0 if deterministic else meta['model']['sac']['initial_std'], meta['model']['sac'].get('std_max', 5.0), meta['model']['sac'].get('bc_actor_weight', 0.))
        agent = create_agent(meta["contract"], meta["model"])
        deterministic_initial = None
        for step in (0, 500, 1000, 5000, 16000, 30000):
            cp = root / "training/checkpoints" / f"step_{step:08d}"
            state, _ = restore_snapshot(cp, agent.state)
            agent = agent.replace(state=state)
            if step == 0:
                initial_states.append(state)
                deterministic_initial = state
            if deterministic:
                assert tree_equal(deterministic_initial.params['modules_actor']['Dense_1'], state.params['modules_actor']['Dense_1'])
                assert tree_equal(deterministic_initial.params['modules_temperature'], state.params['modules_temperature'])
                assert tree_equal(deterministic_initial.opt_states['temperature'], state.opt_states['temperature'])
            actions, stds, qs = [], [], []
            for start in range(0, len(selected), 32):
                ids = np.minimum(np.arange(start, start+32), len(selected)-1)
                count = min(32, len(selected)-start)
                obs = transform_observation({k: v[ids] for k, v in observations.items()}, agent.inputs, agent.image_keys)
                dist = agent.agent.forward_policy(obs, train=False)
                action = np.asarray(dist.mode())
                # Inspect the underlying Gaussian; transformed stddev is not its true variance.
                stds.append(np.zeros_like(action[:count]) if deterministic else np.asarray(dist.distribution.stddev())[:count])
                actions.append(action[:count])
                queries = np.stack([bc[ids], old_large[ids], action])
                qs.append(np.asarray(score(agent.agent, obs, queries))[:, :, :count])
            a, sd, q = np.concatenate(actions), np.concatenate(stds), np.concatenate(qs, axis=2)
            assert np.isfinite(a).all() and np.isfinite(sd).all() and np.isfinite(q).all()
            assert sd.max() <= meta['model']['sac'].get('std_max', 5.0) * (1 + 1e-6)
            result = dict(run=label, step=step, groups={})
            for group in ("demo_validation", "live_policy"):
                mask = groups == group
                speed = np.linalg.norm(a[mask, :3]*100, axis=1)
                delta = q[1, :, mask] - q[0, :, mask]
                result["groups"][group] = dict(
                    observations=int(mask.sum()), mean_abs_action=np.abs(a[mask]).mean(0).tolist(),
                    p95_abs_action=np.quantile(np.abs(a[mask]), .95, axis=0).tolist(),
                    mean_speed_mm_s=float(speed.mean()), p95_speed_mm_s=float(np.quantile(speed, .95)),
                    gaussian_std_mean=None if deterministic else sd[mask].mean(0).tolist(),
                    effective_action_sampling_std_mean=sd[mask].mean(0).tolist(),
                    own_action_minus_bc_q=float((q[2, :, mask] - q[0, :, mask]).mean()),
                    own_action_above_bc=float(((q[2, :, mask] - q[0, :, mask]).mean(axis=-1)>0).mean()),
                    old_sac30000_minus_bc_q=float(delta.mean()),
                    old_sac30000_above_bc=float((delta.mean(axis=-1)>0).mean()))
            results.append(result)
            print("PROBE", label, step, result["groups"]["demo_validation"]["mean_speed_mm_s"], flush=True)
    left, right = initial_states
    assert tree_equal(left.params["modules_critic"], right.params["modules_critic"])
    assert tree_equal(left.params["modules_temperature"], right.params["modules_temperature"])
    for key in left.params["modules_actor"]:
        if key != "Dense_1":  # Only the log-standard-deviation head may differ initially.
            assert tree_equal(left.params["modules_actor"][key], right.params["modules_actor"][key]), key
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--reference-comparison", type=Path,
                        help="Previously verified comparison against the same baseline; add its curves")
    parser.add_argument("--allow-source-change", action="append", default=[],
                        help="Explicitly reviewed environment module changes, e.g. sac_agent.py for std cap")
    args = parser.parse_args()
    configs = [read(p / "training/training-config.json") for p in (args.baseline, args.run)]
    for key in ("split", "batch_size", "warmup", "updates", "terminal_fraction", "seed",
                "reward", "insertion_manifest_sha256", "data_snapshot_sha256"):
        assert configs[0].get(key) == configs[1].get(key), key
    source_names = set(configs[0]['source_sha256']) | set(configs[1]['source_sha256'])
    changed_sources = sorted(k for k in source_names
                             if configs[0]['source_sha256'].get(k) != configs[1]['source_sha256'].get(k))
    assert set(changed_sources) <= set(args.allow_source_change), changed_sources
    models = [json.loads(json.dumps(c["model"])) for c in configs]
    stds = [m["sac"].pop("initial_std") for m in models]
    caps = [m["sac"].pop("std_max", 5.0) for m in models]
    bc_weights = [m['sac'].pop('bc_actor_weight', 0.) for m in models]
    deterministic_modes = []
    for i, model in enumerate(models):
        deterministic = model['sac'].pop('deterministic_ablation', False)
        deterministic_modes.append(deterministic)
        if deterministic:
            assert model['sac'].pop('effective_action_std') == 0
            assert model['sac'].pop('effective_alpha') == 0
            stds[i] = 0.0
    assert all(np.isfinite(s) and s >= 0 for s in stds)
    assert (stds[0], caps[0], bc_weights[0]) != (stds[1], caps[1], bc_weights[1]) and models[0] == models[1]
    for root in (args.baseline, args.run):
        assert read(root / "training/report.json")["steps"] == 30000
        assert read(root / "training/report.json")["status"] == "passed"
    rows = {std_label(std, cap, weight): checkpoint_rows(root)
            for std, cap, weight, root in zip(stds, caps, bc_weights, (args.baseline, args.run))}
    settings = {std_label(std, cap, weight): (std, cap, weight) for std, cap, weight in zip(stds, caps, bc_weights)}
    probes = probe_models(args.baseline.resolve(), args.run.resolve())
    if args.reference_comparison:
        reference = read(args.reference_comparison)
        assert reference["status"] == "passed" and reference["matched_configuration"]
        assert Path(reference["baseline"]).resolve() == args.baseline.resolve()
        reference_series = list(reference["checkpoint_rows"].items())
        assert len(reference_series) == len(reference["initial_stds"])
        reference_caps = reference.get("std_caps", [5.0] * len(reference_series))
        reference_weights = reference.get("bc_actor_weights", [0.] * len(reference_series))
        for std, cap, weight, (old_label, series) in zip(reference["initial_stds"], reference_caps, reference_weights, reference_series):
            label = std_label(std, cap, weight)
            if label in rows:
                assert rows[label] == series, "Reference baseline results changed"
                continue
            rows[label] = series
            settings[label] = (std, cap, weight)
            probes.extend(dict(row, run=label) for row in reference["action_probes"]
                          if row["run"] == old_label)
    summary = dict(status="passed", matched_configuration=True, initial_stds=stds,
                   checkpoint_rows=rows, action_probes=probes,
                   deterministic_ablation=any(deterministic_modes),
                   comparison_caveat="Zero-noise arm also removes entropy and freezes temperature; all training dropout/augmentation retained; BC weights are explicitly listed" if any(deterministic_modes) else None,
                   reference_comparison=str(args.reference_comparison) if args.reference_comparison else None,
                   reviewed_source_changes=changed_sources,
                   task_rollout_evaluated=False, baseline=str(args.baseline.resolve()))
    summary["initial_stds"] = [settings[label][0] for label in rows]
    summary["std_caps"] = [settings[label][1] for label in rows]
    summary["bc_actor_weights"] = [settings[label][2] for label in rows]
    write(args.run / "comparison.json", summary)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for label, series in rows.items():
        steps = [r["step"] for r in series]
        for ax in axes[0]:
            ax.plot(steps, [r["mse"] for r in series], label=label)
        axes[1, 0].plot(steps, [100*r["wrong_sign"] for r in series], label=label)
        pr = [r for r in probes if r["run"] == label]
        axes[1, 1].plot([r["step"] for r in pr],
                        [r["groups"]["demo_validation"]["mean_speed_mm_s"] for r in pr], "o-", label=label)
    axes[0, 0].set(title="Validation action MSE", ylabel="Normalized action MSE")
    axes[0, 1].set(title="Early updates", ylabel="Normalized action MSE", xlim=(0, 5000))
    axes[1, 0].set(title="Validation active-axis wrong sign", ylabel="Percent (113 active components)")
    axes[1, 1].set(title="Deterministic action magnitude (40 validation observations)", ylabel="Mean commanded translation speed (mm/s)")
    for ax in axes.flat:
        ax.set_xlabel("Total SAC updates (first 500: critic only)")
        ax.grid(alpha=.3)
        ax.legend()
    fig.savefig(args.run / "std-comparison.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    for label in rows:
        pr = [row for row in probes if row["run"] == label]
        values = np.array([row["groups"]["demo_validation"].get("effective_action_sampling_std_mean", row["groups"]["demo_validation"]["gaussian_std_mean"]) for row in pr])
        steps = [row["step"] for row in pr]
        line, = ax.plot(steps, values.mean(axis=1), "o-", label=label)
        ax.fill_between(steps, values.min(axis=1), values.max(axis=1), color=line.get_color(), alpha=.15)
    ax.set(xlabel="Total SAC updates", ylabel="Action sampling std (Gaussian pre-tanh; deterministic = 0)",
           title="Sampling noise: axis mean, shaded axis range")
    ax.set_yscale("symlog", linthresh=1e-5)
    ax.grid(alpha=.3)
    ax.legend()
    fig.savefig(args.run / "std-evolution.png", dpi=160)
    plt.close(fig)
    if any(weight > 0 for weight in bc_weights):
        records = [json.loads(line) for line in (args.run / 'training/metrics.jsonl').read_text().splitlines()]
        records = [r for r in records if 'bc_mse' in r['metrics'].get('actor', {})]
        chunks = [records[i:i+250] for i in range(0, len(records), 250)]
        x = [np.mean([r['step'] for r in chunk]) for chunk in chunks]
        fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
        for key in ('q_loss', 'bc_weighted_loss', 'actor_loss'):
            axes[0].plot(x, [np.mean([r['metrics']['actor'][key] for r in c]) for c in chunks], label=key)
        axes[0].set(title='Actor loss components (250-update means)', ylabel='Loss value')
        for key in ('bc_mse',):
            axes[1].plot(x, [np.mean([r['metrics']['actor'][key] for r in c]) for c in chunks], label='Human training BC MSE')
        axes[1].set(title='Human-supervised action error', ylabel='Normalized action MSE')
        for ax in axes:
            ax.set_xlabel('Total updates'); ax.grid(alpha=.3); ax.legend()
        fig.savefig(args.run / 'bc-loss-components.png', dpi=160)
        plt.close(fig)
    print("Comparison verified and saved", flush=True)


if __name__ == "__main__":
    main()
