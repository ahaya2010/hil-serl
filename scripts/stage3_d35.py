"""D3.5 checkpoint inspection and controlled BC label comparison."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from stage3_diagnosis import BASE, ROOT, SEEDS, archive, phase, rollout, write_json
from stage3_diagnosis_metrics import AXES, grouped_errors
from stage3_pipeline import (IMAGE_KEYS, NubelaXSimEnv, checkpoint_roundtrip,
                             learning_modules, load_episodes, replay_from)
from verify_stage3 import sha256

OLD_DIAG = ROOT / "docs/reports/stage3/runs/diagnosis-20260910-d0-d3"


def array_hash(tree):
    import jax
    digest = hashlib.sha256()
    for leaf in jax.tree_util.tree_leaves(tree):
        value = np.asarray(leaf)
        digest.update(str((value.shape, value.dtype)).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def commands_for(item):
    rows = [json.loads(line) for line in (BASE / item["path"]).with_suffix(".jsonl").read_text().splitlines()]
    return np.asarray([row["proposed_action"] for row in rows if row["event"] == "step"], np.float32)


def probe_indices(count):
    return np.unique([0, 1, count//4, count//2, 3*count//4, count-1])


def setup():
    jax = learning_modules()
    from serl_launcher.utils.launcher import make_bc_agent
    spec = NubelaXSimEnv(spec_only=True)
    spec.observation_space.seed(0)
    spec.action_space.seed(0)
    agent = make_bc_agent(0, spec.observation_space.sample(), spec.action_space.sample(), IMAGE_KEYS)
    def forward(params, obs):
        distribution = agent.state.apply_fn({"params": params}, obs, name="actor", train=False)
        return distribution.mean(), distribution.stddev()
    def features(params, obs):
        return agent.state.apply_fn({"params": params}, obs,
            method=lambda module, value: module.modules["actor"].get_features(value))
    return jax, spec, agent, jax.jit(forward), jax.jit(features)


def probes(episodes):
    rows, executed, commanded, indices = [], [], [], []
    for item, data in episodes:
        commands = commands_for(item)
        assert commands.shape == data["actions"].shape
        for index in probe_indices(len(commands)):
            rows.append({key: data[key][index][None] for key in ("state", *IMAGE_KEYS)})
            executed.append(data["actions"][index])
            commanded.append(commands[index])
            indices.append(dict(episode=item["index"], frame=int(index), delay=item["randomization"]["delay_steps"]))
    return ({key: np.stack([row[key] for row in rows]) for key in rows[0]},
            np.asarray(executed), np.asarray(commanded), indices)


def predict(agent, forward, obs):
    means, stds = [], []
    for offset in range(0, len(obs["state"]), 64):
        batch = {key: value[offset:offset+64] for key, value in obs.items()}
        count = len(batch["state"])
        batch = {key: np.pad(value, [(0, 64-count)]+[(0, 0)]*(value.ndim-1), mode="edge") for key, value in batch.items()}
        mean, std = forward(agent.state.params, batch)
        means.append(np.asarray(mean)[:count])
        stds.append(np.asarray(std)[:count])
    return np.concatenate(means), np.concatenate(stds)


def mean_metrics(mean, std, target):
    error = mean.astype(np.float64)-target
    nll = .5*(error/std)**2 + np.log(std) + .5*np.log(2*np.pi)
    return dict(rmse=np.sqrt(np.mean(error**2, axis=0)).tolist(),
                clip_rmse=np.sqrt(np.mean((np.clip(mean, -1, 1)-target)**2, axis=0)).tolist(),
                nll=np.mean(nll, axis=0).tolist(), std_quantiles=np.quantile(std, [.05, .5, .95], axis=0).tolist())


def inspect_checkpoints(run):
    from flax.training import checkpoints
    jax, spec, initial, forward, features = setup()
    all_probes = {}
    for split in ("train", "validation"):
        all_probes[split] = probes(load_episodes(BASE, split, expert_only=True))
    write_json(run / "probe-manifest.json", {split: dict(rows=values[3], observations_sha256=array_hash(values[0]))
                                            for split, values in all_probes.items()})
    records = []
    for step in (0, 500, 1000):
        agent = initial if step == 0 else initial.replace(state=checkpoints.restore_checkpoint(
            str(BASE / "bc-checkpoints" / f"checkpoint_{step}"), initial.state))
        assert int(agent.state.step) == step
        for split, (obs, executed, commanded, _) in all_probes.items():
            mean, std = predict(agent, forward, obs)
            row = dict(step=step, split=split, executed=mean_metrics(mean, std, executed),
                       commanded=mean_metrics(mean, std, commanded))
            records.append(row)
            np.savez_compressed(run / f"probe-{split}-{step}.npz", mean=mean, std=std,
                                executed=executed, commanded=commanded)
        print(f"Checkpoint {step}: probe inference complete", flush=True)
    write_json(run / "checkpoint-axis-metrics.json", records)
    fig, axes = plt.subplots(3, 2, figsize=(11, 9))
    for axis, panel in enumerate(axes.flat):
        for split in all_probes:
            selected = [row for row in records if row["split"] == split]
            panel.scatter([row["step"] for row in selected], [row["executed"]["rmse"][axis] for row in selected], label=split)
        panel.axhline(.05, color="black", linestyle="--")
        panel.set_title(AXES[axis])
        panel.set_xlabel("Checkpoint step (unrecorded intervals omitted)")
        panel.set_ylabel("Normalized action RMSE")
    axes.flat[0].legend()
    fig.tight_layout()
    fig.savefig(run / "loss-per-axis.png", dpi=120)
    plt.close(fig)
    fig, axes = plt.subplots(2, 1, figsize=(10, 7))
    selected = [row for row in records if row["split"] == "train"]
    for axis, name in enumerate(AXES):
        axes[0].scatter([row["step"] for row in selected], [row["executed"]["nll"][axis] for row in selected], label=name)
        axes[1].scatter([row["step"] for row in selected], [row["executed"]["std_quantiles"][1][axis] for row in selected], label=name)
    axes[0].set_ylabel("Per-axis Gaussian NLL")
    axes[1].set_ylabel("Median predicted std")
    axes[1].set_xlabel("Checkpoint step")
    axes[0].legend(ncol=6)
    fig.tight_layout()
    fig.savefig(run / "nll-and-std-per-axis.png", dpi=120)
    plt.close(fig)
    obs = {key: value[:64].copy() for key, value in all_probes["train"][0].items()}
    mean, _ = predict(agent, forward, obs)
    response = []
    for axis in (0, 1):
        plus = {key: value.copy() for key, value in obs.items()}
        minus = {key: value.copy() for key, value in obs.items()}
        plus["state"][:, 0, axis] += .001
        minus["state"][:, 0, axis] -= .001
        high, _ = predict(agent, forward, plus)
        low, _ = predict(agent, forward, minus)
        response.append(dict(input_axis=AXES[axis], delta_m=.001,
            mean_abs_action_change=np.mean(np.abs(high-low), axis=0).tolist(),
            mean_derivative_per_m=np.mean((high-low)/.002, axis=0).tolist()))
    write_json(run / "input-sensitivity.json", dict(results=response,
        caveat="Counterfactual proprio probes with fixed images, not physical trajectories or causal proof",
        policy_head="raw Gaussian with observation-dependent std, environment clipping",
        encoder_stop_gradient=True, initial_state_sha256=array_hash(initial.state)))
    spec.close()
    return records


def action_shapes(run):
    with np.load(OLD_DIAG / "open-loop/train.npz", allow_pickle=False) as data:
        labels = {key: data[key] for key in ("executed", "proposed", "state", "phase", "delay", "episode", "predicted")}
    masks = dict(all=np.ones(len(labels["executed"]), bool), approach=labels["phase"] == "approach",
                 oracle_hold=labels["proposed"][:, 2] >= -.4)
    masks.update({f"delay_{delay}": labels["delay"] == delay for delay in (0, 1, 2)})
    result = {}
    for group, mask in masks.items():
        result[group] = dict(count=int(mask.sum()), episodes=len(np.unique(labels["episode"][mask])))
        for name in ("executed", "proposed"):
            xy = labels[name][mask, :2]
            result[group][name] = dict(positive=np.mean(xy > .9, axis=0).tolist(), negative=np.mean(xy < -.9, axis=0).tolist(),
                                      boundary=np.mean(np.abs(xy) > .9, axis=0).tolist(), center=np.mean(np.abs(xy) < .1, axis=0).tolist())
    save_bins = []
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for axis, panel in enumerate(axes):
        for name in ("executed", "proposed"):
            panel.hist(labels[name][:, axis], bins=np.linspace(-1, 1, 65), histtype="step", label=name)
        panel.set_title(AXES[axis])
        panel.set_xlabel("Normalized action")
        panel.set_ylabel("Transitions")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(run / "train-action-hist-xy.png", dpi=120)
    plt.close(fig)
    fig, panel = plt.subplots(figsize=(10, 4))
    positions = np.arange(len(masks))
    for axis, name in enumerate(AXES[:2]):
        panel.bar(positions+(axis-.5)*.35, [result[group]["executed"]["boundary"][axis]*100 for group in masks], .35, label=name)
    panel.set_xticks(positions, [f"{group}\nn={result[group]['count']}" for group in masks])
    panel.set_ylabel("Fraction |action| > 0.9 (%)")
    panel.legend()
    fig.tight_layout()
    fig.savefig(run / "action-boundary-ratios.png", dpi=120)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    edges = np.array([-np.inf, -.006, -.002, -.00035, 0, .00035, .002, .006, np.inf])
    for axis, panel in enumerate(axes):
        for low, high in zip(edges[:-1], edges[1:]):
            mask = (labels["state"][:, axis] >= low) & (labels["state"][:, axis] < high)
            if not mask.any():
                continue
            x = float(labels["state"][mask, axis].mean()*1000)
            entry = dict(axis=AXES[axis], low_m=float(low) if np.isfinite(low) else None,
                high_m=float(high) if np.isfinite(high) else None, count=int(mask.sum()),
                episodes=len(np.unique(labels["episode"][mask])), mean_position_mm=x)
            for name in ("executed", "proposed", "predicted"):
                values = labels[name][mask, axis]
                entry[name] = dict(mean=float(values.mean()), std=float(values.std()))
            save_bins.append(entry)
        rows = [row for row in save_bins if row["axis"] == AXES[axis]]
        for name in ("executed", "proposed", "predicted"):
            panel.plot([row["mean_position_mm"] for row in rows], [row[name]["mean"] for row in rows], "o-", label=name)
        panel.set_xlabel(f"TCP {AXES[axis]} offset from hole (mm)")
        panel.set_ylabel("Mean normalized action")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(run / "xy-error-vs-action.png", dpi=120)
    plt.close(fig)
    write_json(run / "action-shape.json", dict(groups=result, conditional_bins=save_bins))


def full_evaluation(run, label, agent, forward, episodes_by_split):
    for split, episodes in episodes_by_split.items():
        arrays = {key: [] for key in ("predicted", "proposed", "executed", "episode", "phase", "delay")}
        for item, data in episodes:
            obs = {key: data[key][:-1, None] for key in ("state", *IMAGE_KEYS)}
            mean, _ = predict(agent, forward, obs)
            commands = commands_for(item)
            from stage3_diagnosis import phase_label
            values = dict(predicted=mean, proposed=commands, executed=data["actions"],
                episode=np.full(len(mean), item["index"]), delay=np.full(len(mean), item["randomization"]["delay_steps"]),
                phase=np.array([phase_label(state, np.linalg.norm(state[12:15]) > 1e-6) for state in data["state"][:-1]]))
            for key in arrays:
                arrays[key].append(values[key])
        arrays = {key: np.concatenate(values) for key, values in arrays.items()}
        np.savez_compressed(run / f"open-loop-{label}-{split}.npz", **arrays)
        write_json(run / f"open-loop-{label}-{split}.json", grouped_errors(arrays))


def paired_bootstrap(a, b, targets, episode, repeats=1000):
    ids = np.unique(episode)
    counts = np.array([(episode == index).sum() for index in ids])
    ea = np.array([np.sum((a[episode == index, :2]-targets[episode == index, :2])**2, axis=0) for index in ids])
    eb = np.array([np.sum((b[episode == index, :2]-targets[episode == index, :2])**2, axis=0) for index in ids])
    selected = np.random.default_rng(35).integers(len(ids), size=(repeats, len(ids)))
    denominator = counts[selected].sum(axis=1)[:, None]
    difference = np.sqrt(ea[selected].sum(axis=1)/denominator)-np.sqrt(eb[selected].sum(axis=1)/denominator)
    return np.quantile(difference, [.025, .975], axis=0).tolist()


def compare_labels(run):
    decision = json.loads((run / "experiment-decision.json").read_text())
    assert decision["experiment"] == "labels_only" and decision["updates_per_arm"] == 1000
    jax, spec, initial, forward, features = setup()
    episodes = {split: load_episodes(BASE, split, expert_only=True) for split in ("train", "validation")}
    all_probes = {split: probes(items) for split, items in episodes.items()}
    prior_probe = json.loads((run / "probe-manifest.json").read_text())
    for split, values in all_probes.items():
        assert array_hash(values[0]) == prior_probe[split]["observations_sha256"]
    sampling_hashes, rng_hashes = {}, {}
    results = {}
    for label in ("executed", "commanded"):
        arm = run / label
        arm.mkdir()
        agent = initial
        labeled = [(item, {**data, "actions": commands_for(item)}) if label == "commanded" else (item, data)
                   for item, data in episodes["train"]]
        np.savez_compressed(run / f"labels-{label}.npz", actions=np.concatenate([data["actions"] for _, data in labeled]))
        replay = replay_from(labeled, spec, 4)
        sampling_hashes[label], rng_hashes[label] = [], []
        with (arm / "training-dynamics.jsonl").open("w") as handle:
            started = time.monotonic()
            for step in range(1001):
                if step:
                    batch = replay.sample(16)
                    sampling_hashes[label].append(array_hash({key: value for key, value in batch.items() if key != "actions"}))
                    rng_hashes[label].append(array_hash(agent.state.rng))
                    if label == "commanded":
                        assert sampling_hashes[label][-1] == sampling_hashes["executed"][step-1]
                        assert rng_hashes[label][-1] == rng_hashes["executed"][step-1]
                    agent, metrics = agent.update(jax.device_put(batch))
                if step % 50 == 0:
                    record = dict(step=step, elapsed_s=time.monotonic()-started, probes={})
                    for split, (obs, executed, commanded, _) in all_probes.items():
                        mean, std = predict(agent, forward, obs)
                        record["probes"][split] = dict(executed=mean_metrics(mean, std, executed), commanded=mean_metrics(mean, std, commanded))
                    if step:
                        record["training"] = jax.tree_util.tree_map(lambda x: float(x), metrics)
                    handle.write(json.dumps(record, allow_nan=False)+"\n")
                    handle.flush()
                    print(f"{label} step {step}: train XY {record['probes']['train']['commanded']['rmse'][:2]}", flush=True)
                if step in (500, 1000):
                    checkpoint_roundtrip(arm / "checkpoints", agent.state, initial.state, step)
            state = checkpoint_roundtrip(arm / "final", agent.state, initial.state, 1000)
            agent = agent.replace(state=state)
        full_evaluation(run, label, agent, forward, episodes)
        if label == "executed":
            expected = json.loads((run / "checkpoint-axis-metrics.json").read_text())
            for split in episodes:
                reference = next(row for row in expected if row["step"] == 1000 and row["split"] == split)
                np.testing.assert_allclose(record["probes"][split]["executed"]["rmse"], reference["executed"]["rmse"], atol=1e-4, rtol=0)
        trajectories = [rollout(run, label, seed, agent, lambda obs: features(agent.state.params, obs)) for seed in SEEDS]
        results[label] = dict(successes=sum(row["success"] for row in trajectories), episodes=trajectories)
        write_json(run / f"rollouts-{label}.json", results[label])
        if label == "executed":
            assert results[label]["successes"] == 0 and all(row["reason"] == "time_limit" for row in trajectories)
        del replay
    write_json(run / "sampling-and-rng-hashes.json", dict(sampling=sampling_hashes, augmentation_dropout_rng=rng_hashes))
    comparisons = {}
    for split in episodes:
        with np.load(run / f"open-loop-executed-{split}.npz", allow_pickle=False) as a:
            with np.load(run / f"open-loop-commanded-{split}.npz", allow_pickle=False) as b:
                np.testing.assert_array_equal(a["episode"], b["episode"])
                np.testing.assert_array_equal(a["proposed"], b["proposed"])
                ra = np.sqrt(np.mean((a["predicted"][:, :2]-a["proposed"][:, :2])**2, axis=0))
                rb = np.sqrt(np.mean((b["predicted"][:, :2]-b["proposed"][:, :2])**2, axis=0))
                ci = paired_bootstrap(a["predicted"], b["predicted"], a["proposed"], a["episode"])
                comparisons[split] = dict(executed_arm_rmse=ra.tolist(), commanded_arm_rmse=rb.tolist(),
                    relative_reduction=(1-rb/ra).tolist(), bootstrap_improvement_95ci=ci,
                    gate=bool(np.all(rb < .1) and np.all(rb/ra <= .7) and np.all(np.array(ci)[0] > 0)))
    write_json(run / "paired-comparison.json", dict(splits=comparisons, label_gate=all(row["gate"] for row in comparisons.values()),
                                                   rollouts={key: row["successes"] for key, row in results.items()}))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for axis, panel in enumerate(axes):
        for label in results:
            rows = [json.loads(line) for line in (run / label / "training-dynamics.jsonl").read_text().splitlines()]
            panel.plot([row["step"] for row in rows], [row["probes"]["train"]["commanded"]["rmse"][axis] for row in rows], label=label)
        panel.set_title(AXES[axis])
        panel.set_xlabel("Updates")
        panel.set_ylabel("Common commanded-target RMSE")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(run / "label-ablation-per-axis.png", dpi=120)
    plt.close(fig)
    write_json(run / "ablation-manifest.json", dict(initial_state_sha256=array_hash(initial.state), updates_per_arm=1000,
        differing_variable="actions labels only", seed=0, replay_seed=4, batch_size=16, evaluation_seeds=SEEDS,
        labels_sha256={label: sha256(run / f"labels-{label}.npz") for label in results},
        sampling_and_rng_matched=True, checkpoint_restored=True))
    spec.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("inspect", "compare"))
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    assert args.name.startswith("diagnosis-d35-") and Path(args.name).name == args.name
    report = ROOT / "docs/reports/stage3" / args.name
    run = ROOT / "docs/reports/stage3/runs" / args.name
    os.umask(0o022)
    if args.phase == "inspect":
        run.mkdir(parents=True, exist_ok=False)
        report.mkdir(parents=True, exist_ok=False)
        source = {str(Path(__file__).relative_to(ROOT)): sha256(Path(__file__)),
                  "docs/stage3-diagnosis-plan.md": sha256(ROOT / "docs/stage3-diagnosis-plan.md")}
        write_json(run / "manifest.json", dict(source_sha256=source, command=[sys.executable, *sys.argv],
            git_sha=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(), baseline=str(BASE), prior_diagnosis=str(OLD_DIAG)))
    else:
        assert (run / "checkpoint-axis-metrics.json").exists()
    status = dict(phase=args.phase, status="failed")
    try:
        with phase(run, args.phase):
            if args.phase == "inspect":
                action_shapes(run)
                inspect_checkpoints(run)
            else:
                compare_labels(run)
        status["status"] = "completed"
    except Exception:
        import traceback
        (run / f"{args.phase}-error.log").write_text(traceback.format_exc())
        raise
    finally:
        write_json(run / f"{args.phase}-status.json", status)
        archive(run, report)
        print(f"Artifacts: {run}", flush=True)


if __name__ == "__main__":
    main()
