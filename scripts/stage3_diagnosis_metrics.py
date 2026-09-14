"""Offline metrics and plots for the frozen BC diagnosis; no optimizer calls."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.distance import cdist

AXES = ("x", "y", "z", "rx", "ry", "rz")


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def error_metrics(prediction, target, episodes):
    error = prediction.astype(np.float64) - target
    mse = np.mean(error**2, axis=0)
    variance = np.var(target.astype(np.float64), axis=0)
    p95 = np.quantile(np.abs(error), .95, axis=0)
    agreements = {}
    for label, mask in (("descend", target[:, 2] < -.4), ("hold", target[:, 2] >= -.4)):
        agreements[label] = dict(count=int(mask.sum()), accuracy=float(np.mean(
            (prediction[mask, 2] < -.4) == (target[mask, 2] < -.4))) if mask.any() else None)
    gate = bool(np.all(np.sqrt(mse) <= .05) and np.all(p95 <= .10)
                and all(row["accuracy"] is None or row["accuracy"] >= .95 for row in agreements.values()))
    return dict(transitions=len(target), episodes=len(np.unique(episodes)),
        insufficient_episode_support=len(np.unique(episodes)) < 5,
        rmse=np.sqrt(mse).tolist(), mse=mse.tolist(), p95_absolute=p95.tolist(),
        bias=np.mean(error, axis=0).tolist(), target_variance=variance.tolist(),
        mse_over_variance=[float(m/v) if v >= 1e-6 else None for m, v in zip(mse, variance)],
        near_constant_axes=[AXES[i] for i, value in enumerate(variance) if value < 1e-6],
        command_classes=agreements, absolute_gate="passed" if gate else "failed")


def grouped_errors(data):
    masks = {"all": np.ones(len(data["predicted"]), bool)}
    masks.update({f"phase:{phase}": data["phase"] == phase for phase in np.unique(data["phase"])})
    masks.update({f"delay:{delay}": data["delay"] == delay for delay in np.unique(data["delay"])})
    for phase in np.unique(data["phase"]):
        for delay in np.unique(data["delay"]):
            mask = (data["phase"] == phase) & (data["delay"] == delay)
            if mask.any():
                masks[f"phase:{phase},delay:{delay}"] = mask
    groups = {name: {label: error_metrics(data["predicted"][mask], data[label][mask], data["episode"][mask])
                      for label in ("executed", "proposed")} for name, mask in masks.items()}
    gated = [value["proposed"] for key, value in groups.items() if key == "all" or (key.startswith("phase:") and "," not in key)]
    return dict(gate="passed" if all(row["absolute_gate"] == "passed" and not row["insufficient_episode_support"]
                                     for row in gated) else "failed", groups=groups,
        note="Relative variance ratios are diagnostic, not a relaxation of control accuracy; archived contact uses force proxy.")


def nearest_distances(query, train, query_episodes=None, train_episodes=None):
    values = []
    for start in range(0, len(query), 128):
        distances = cdist(query[start:start+128], train, metric="sqeuclidean")
        if query_episodes is not None:
            distances[query_episodes[start:start+128, None] == train_episodes[None]] = np.inf
        values.append(np.sqrt(np.min(distances, axis=1) / train.shape[1]))
        if start % 4096 == 0:
            print(f"Nearest-neighbor distances {start}/{len(query)} dim={train.shape[1]}", flush=True)
    return np.concatenate(values)


def action_summary(values, bins):
    return dict(count=len(values), quantiles=np.quantile(values, [0, .05, .5, .95, 1], axis=0).tolist(),
        saturation_fraction=np.mean(np.abs(values) >= .999, axis=0).tolist(),
        histogram=[np.histogram(values[:, axis], bins=bins[axis])[0].tolist() for axis in range(6)])


def distributions_and_plots(run, combined):
    train = combined["train"]
    output = run / "distribution"
    output.mkdir(exist_ok=True)
    plots = run / "plots"
    plots.mkdir(exist_ok=True)
    rollouts = {}
    for condition in ("baseline", "zero-delay", "oracle"):
        items = []
        for path in sorted((run / "rollouts" / condition).glob("*.npz")):
            with np.load(path, allow_pickle=False) as archive:
                data = {key: archive[key] for key in archive.files}
            records = [json.loads(line) for line in path.with_suffix(".jsonl").read_text().splitlines()]
            seed = int(path.stem)
            data["seed"] = np.full(len(data["commands"]), seed)
            data["delay"] = np.full(len(data["commands"]), records[0]["randomization"]["delay_steps"])
            data["state"] = data["state"][:-1]
            items.append(data)
            if condition == "baseline":
                fig, axes = plt.subplots(4, 2, figsize=(12, 11), sharex=True)
                for axis, name in enumerate(AXES):
                    panel = axes.flat[axis]
                    panel.plot(data["sim_time"], data["bc_raw"][:, axis], label="BC raw")
                    panel.plot(data["sim_time"], data["oracle"][:, axis], label="Oracle")
                    panel.plot(data["sim_time"], data["bc_raw"][:, axis]-data["oracle"][:, axis],
                               alpha=.6, label="Difference")
                    panel.set_ylabel(name)
                axes.flat[0].legend(fontsize=8)
                axes.flat[6].plot(data["sim_time"], np.linalg.norm(data["state"][:, :2], axis=1)*1000, label="XY error mm")
                axes.flat[6].plot(data["sim_time"], (.05-data["state"][:, 2])*1000, label="Depth mm")
                axes.flat[6].legend(fontsize=8)
                axes.flat[7].plot(data["sim_time"], np.linalg.norm(data["state"][:, 12:15], axis=1), label="Contact force N")
                axes.flat[7].legend(fontsize=8)
                for panel in axes[-1]:
                    panel.set_xlabel("Simulation seconds")
                fig.suptitle(f"Frozen BC vs same-state oracle, seed {seed}")
                fig.tight_layout()
                fig.savefig(plots / f"actions-{seed}.png", dpi=110)
                plt.close(fig)
        keys = ("bc_raw", "commands", "oracle", "features", "state", "phase", "seed", "delay", "sim_time")
        rollouts[condition] = {key: np.concatenate([item[key] for item in items]) for key in keys}
    baseline = rollouts["baseline"]
    sources = dict(train_executed=(train["executed"], train), train_proposed=(train["proposed"], train),
                   deploy_bc_raw=(baseline["bc_raw"], baseline), deploy_command=(baseline["commands"], baseline))
    all_actions = np.concatenate([value[0] for value in sources.values()])
    bins = [np.linspace(min(-1., all_actions[:, axis].min()), max(1., all_actions[:, axis].max()), 65) for axis in range(6)]
    action_report = dict(bin_edges=[value.tolist() for value in bins], sources={})
    for name, (values, metadata) in sources.items():
        groups = {"all": action_summary(values, bins)}
        for phase in np.unique(metadata["phase"]):
            for delay in np.unique(metadata["delay"]):
                mask = (metadata["phase"] == phase) & (metadata["delay"] == delay)
                if mask.any():
                    groups[f"phase:{phase},delay:{delay}"] = action_summary(values[mask], bins)
        action_report["sources"][name] = groups
    save_json(output / "actions.json", action_report)
    fig, axes = plt.subplots(3, 2, figsize=(12, 9))
    for axis, panel in enumerate(axes.flat):
        for name, (values, _) in sources.items():
            panel.hist(values[:, axis], bins=bins[axis], density=True, histtype="step", label=name)
        panel.set_title(AXES[axis])
    axes.flat[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(plots / "action-distributions.png", dpi=120)
    plt.close(fig)
    distribution_report = {}
    for space in ("state", "features"):
        mean = train[space].mean(axis=0, dtype=np.float64)
        std = train[space].std(axis=0, dtype=np.float64)
        scale = np.where(std < 1e-6, 1., std)
        reference = (train[space]-mean)/scale
        distances = nearest_distances(reference, reference, train["episode"], train["episode"])
        threshold = float(np.quantile(distances, .99))
        arrays = dict(mean=mean, scale=scale, train_distance=distances, train_episode=train["episode"],
                      train_frame=train["frame"], threshold=np.array(threshold))
        distribution_report[space] = dict(reference_99pct=threshold, normalization="training-only standard deviation; constant axes scale=1",
                                        distance="RMS standardized Euclidean, nearest reference from another episode", conditions={})
        for condition, data in rollouts.items():
            values = nearest_distances((data[space]-mean)/scale, reference)
            arrays[f"{condition}_distance"] = values
            arrays[f"{condition}_seed"] = data["seed"]
            arrays[f"{condition}_time"] = data["sim_time"]
            per_seed = []
            for seed in np.unique(data["seed"]):
                mask = data["seed"] == seed
                outside = np.flatnonzero(values[mask] > threshold)
                per_seed.append(dict(seed=int(seed), outside_fraction=float(np.mean(values[mask] > threshold)),
                    first_outside_step=int(outside[0]) if len(outside) else None))
            distribution_report[space]["conditions"][condition] = dict(outside_fraction=float(np.mean(values > threshold)),
                median_distance=float(np.median(values)), per_seed=per_seed)
        np.savez_compressed(output / f"{space}-distances.npz", **arrays)
        fig, panel = plt.subplots(figsize=(9, 4))
        panel.hist(distances, bins=60, density=True, histtype="step", label="Train cross-episode")
        for condition in rollouts:
            panel.hist(arrays[f"{condition}_distance"], bins=60, density=True, histtype="step", label=condition)
        panel.axvline(threshold, color="black", linestyle="--", label="Train 99th percentile")
        panel.set_xlabel(f"Nearest-neighbor standardized RMS distance ({space})")
        panel.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(plots / f"{space}-distances.png", dpi=120)
        plt.close(fig)
    save_json(output / "state-and-features.json", distribution_report)
    errors = {}
    for phase in np.unique(baseline["phase"]):
        mask = baseline["phase"] == phase
        errors[str(phase)] = error_metrics(baseline["bc_raw"][mask], baseline["oracle"][mask], baseline["seed"][mask])
    save_json(output / "oracle-errors-by-phase.json", errors)
