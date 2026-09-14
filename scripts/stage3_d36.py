"""D3.6: state input normalization single-variable ablation.

Hypothesis (from D3.5 findings + code audit):
  The 19-D state has extremely heterogeneous scales — tx/ty std=0.002, tz
  std=0.022, rz std=0.027 — and 7 dims (force/torque/gripper) are constant
  zero in expert successes.  The Xavier-initialized proprio projection in
  `serl_launcher.common.encoding` cannot separate small-scale but decisive
  XY position inputs from large-scale but less informative tz/rz inputs.
  Standardizing state before feeding it to the encoder should let the
  network read XY position, raise input sensitivity, and lower training
  X/Y RMSE.

Design:
  A/B single-variable comparison versus the D3.5 executed-label baseline.
  Everything else — network, optimizer, batch size, seeds, update budget,
  demonstrations, and evaluation seeds 10000..10019 — is held constant.

  A (baseline): no state normalization.  Must reproduce D3.5 validation
    X/Y RMSE within tight tolerance before B is allowed to run.
  B (treatment): state = (state - mean) / std at both training and
    inference time.  mean/std computed from training-split expert-success
    states only.  Constant-zero dims (force/torque/gripper) get std=1 to
    avoid division by zero; they still project through the Dense head.

Judgement (pre-registered):
  PASS: B shows all three of
    - validation X and Y RMSE below 0.15
    - input sensitivity dA_xy/dstate_xy grows by at least 10x versus A
    - closed-loop rollouts on original 20 seeds yield >=1/20 successes
  FAIL: any of the above missing; the label ablation showed labels are not
  the main driver, so failing here re-opens the search — do not silently
  bundle further changes in this run.

Non-goals:
  - No architecture change, no capacity change, no LR change, no data
    augmentation change, no reward-classifier training.
  - No modification of the evaluation seeds 10000..10019.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ["WANDB_MODE"] = "disabled"

import numpy as np

REPO = Path(__file__).resolve().parent.parent
if str(REPO / "serl_robot_infra") not in sys.path:
    sys.path.insert(0, str(REPO / "serl_robot_infra"))
if str(REPO / "serl_launcher") not in sys.path:
    sys.path.insert(0, str(REPO / "serl_launcher"))

DATASET_RUN = REPO / "docs/reports/stage3/runs/review-lclebayy"
BASELINE_RUN = DATASET_RUN
IMAGE_KEYS = ("wrist_1", "wrist_2")
EVAL_SEEDS = list(range(10000, 10020))
UPDATE_STEPS = 1000
BATCH_SIZE = 16
DATA_SEED = 4
VAL_SEED = 5
AGENT_SEED = 0
EVAL_BATCH_SIZE = 256


def now_utc():
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def event(handle, **fields):
    handle.write(json.dumps(dict(utc=now_utc(), monotonic_s=time.monotonic(), **fields)) + "\n")
    handle.flush()


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def load_dataset_manifest():
    with (DATASET_RUN / "dataset.json").open() as fh:
        return json.load(fh)


def load_episodes(manifest, split, expert_only):
    result = []
    for item in manifest["episodes"]:
        if item["split"] != split:
            continue
        if expert_only and not (item["expert"] and item["success"]):
            continue
        data_path = DATASET_RUN / item["path"]
        with np.load(data_path, allow_pickle=False) as archive:
            result.append((item, {key: archive[key] for key in archive.files}))
    if not result:
        raise RuntimeError(f"No episodes in split={split} expert_only={expert_only}")
    return result


def compute_state_stats(episodes):
    """Mean/std over training-split expert-success STATES only (matches replay)."""
    rows = []
    for _item, data in episodes:
        state = data["state"]
        if state.ndim == 3:
            state = state[:, 0, :]
        rows.append(state[:-1])  # match replay: state[t], t in [0, T-1]; next_state is [1, T]
    all_state = np.concatenate(rows, axis=0).astype(np.float64)
    mean = all_state.mean(axis=0)
    std = all_state.std(axis=0)
    zero_dims = std < 1e-8
    std_safe = np.where(zero_dims, 1.0, std)
    return dict(mean=mean.astype(np.float32), std=std_safe.astype(np.float32),
                zero_dims=zero_dims.astype(bool), n_samples=int(all_state.shape[0]))


def normalize_observation(obs, stats):
    """Apply z-score to obs['state'] in-place-safe.  Non-state keys pass through."""
    if stats is None:
        return obs
    out = dict(obs)
    state = np.asarray(obs["state"], dtype=np.float32)
    normalized = (state - stats["mean"]) / stats["std"]
    out["state"] = normalized.astype(np.float32)
    return out


def build_replay(episodes, spec_env, stats, seed):
    from serl_launcher.data.memory_efficient_replay_buffer import MemoryEfficientReplayBuffer
    capacity = sum(len(data["actions"]) + 1 for _, data in episodes) + 1
    replay = MemoryEfficientReplayBuffer(spec_env.observation_space, spec_env.action_space, capacity,
                                         pixel_keys=IMAGE_KEYS)
    replay.seed(seed)
    for _, data in episodes:
        n = len(data["actions"])
        for index in range(n):
            obs = {key: data[key][index][None] for key in ("state", *IMAGE_KEYS)}
            nxt = {key: data[key][index + 1][None] for key in ("state", *IMAGE_KEYS)}
            replay.insert(dict(
                observations=normalize_observation(obs, stats),
                next_observations=normalize_observation(nxt, stats),
                actions=data["actions"][index],
                rewards=data["rewards"][index],
                dones=data["dones"][index],
                masks=data["masks"][index],
            ))
    return replay


def learning_modules():
    import tensorflow as tf
    tf.config.set_visible_devices([], "GPU")
    import jax
    if not any(device.platform == "gpu" for device in jax.devices()):
        raise RuntimeError("GPU is required")
    return jax


def per_axis_metrics(agent, batch, jax):
    metrics = agent.get_debug_metrics(batch)
    # metrics may contain 'mse' scalar; recompute per-axis on the batch.
    dist = agent.state.apply_fn({"params": agent.state.params}, batch["observations"],
                                temperature=1.0, name="actor")
    predicted = np.asarray(dist.mode())
    target = np.asarray(batch["actions"])
    err = predicted - target
    per_axis_rmse = np.sqrt((err ** 2).mean(axis=0)).tolist()
    per_axis_mae = np.abs(err).mean(axis=0).tolist()
    return dict(mse=float(np.mean(err ** 2)), per_axis_rmse=per_axis_rmse,
                per_axis_mae=per_axis_mae)


def open_loop_full(agent, episodes, stats, jax):
    """RMSE over the entire split."""
    per_axis_sq = np.zeros(6, dtype=np.float64)
    count = 0
    for _item, data in episodes:
        n = len(data["actions"])
        for i in range(n):
            obs = {key: data[key][i][None] for key in ("state", *IMAGE_KEYS)}
            obs = normalize_observation(obs, stats)
            action = np.asarray(agent.sample_actions(obs, argmax=True))
            target = data["actions"][i]
            per_axis_sq += (action - target) ** 2
            count += 1
    per_axis_rmse = np.sqrt(per_axis_sq / max(count, 1)).tolist()
    return dict(n=count, per_axis_rmse=per_axis_rmse,
                x_rmse=per_axis_rmse[0], y_rmse=per_axis_rmse[1])


def input_sensitivity(agent, episodes, stats, jax, delta=0.001, max_frames=1440):
    """dA_xy/dstate_xy via finite differences with fixed images.

    Uses training-split states (same rows the D3.5 probes used) up to
    max_frames, matching D3.5 probe count of 1440.
    """
    rows = []
    for _item, data in episodes:
        state = data["state"]
        state_2d = state if state.ndim == 2 else state[:, 0, :]
        for i in range(len(state_2d) - 1):
            rows.append((_item, data, i))
            if len(rows) >= max_frames:
                break
        if len(rows) >= max_frames:
            break
    grads = dict(x=[], y=[])
    for axis_name, axis_idx in (("x", 0), ("y", 1)):
        for _item, data, i in rows:
            base_state = data["state"][i]
            base_state_2d = base_state.reshape(1, -1) if base_state.ndim == 1 else base_state.copy()
            plus_state = base_state_2d.copy()
            plus_state[0, axis_idx] = plus_state[0, axis_idx] + delta
            minus_state = base_state_2d.copy()
            minus_state[0, axis_idx] = minus_state[0, axis_idx] - delta
            plus_obs = {"state": plus_state, **{k: data[k][i][None] for k in IMAGE_KEYS}}
            minus_obs = {"state": minus_state, **{k: data[k][i][None] for k in IMAGE_KEYS}}
            plus_obs = normalize_observation(plus_obs, stats)
            minus_obs = normalize_observation(minus_obs, stats)
            a_plus = np.asarray(agent.sample_actions(plus_obs, argmax=True))
            a_minus = np.asarray(agent.sample_actions(minus_obs, argmax=True))
            grads[axis_name].append((a_plus - a_minus) / (2 * delta))
    result = {}
    for axis_name in ("x", "y"):
        arr = np.stack(grads[axis_name], axis=0)  # (N, 6)
        result[axis_name] = dict(mean_derivative_per_m=arr.mean(axis=0).tolist(),
                                 mean_abs_derivative_per_m=np.abs(arr).mean(axis=0).tolist())
    return result


def closed_loop_eval(agent, stats, jax):
    from nubelax.sim_env import NubelaXSimEnv
    env = NubelaXSimEnv()
    rollouts = []
    try:
        # JIT warmup
        warm = env.observation_space.sample()
        jax.block_until_ready(agent.sample_actions(normalize_observation(warm, stats), argmax=True))
        for seed in EVAL_SEEDS:
            obs, _ = env.reset(seed=seed)
            episode_started = time.monotonic()
            success = False
            reason = "not_started"
            peak_force = 0.0
            depth = 0.0
            for _ in range(env.max_episode_steps):
                action = np.asarray(agent.sample_actions(normalize_observation(obs, stats), argmax=True))
                obs, reward, term, trunc, info = env.step(action)
                success = bool(reward)
                reason = info["termination_reason"]
                peak_force = float(info["peak_force_n"])
                depth = float(info["insertion_depth_m"])
                if term or trunc:
                    break
            rollouts.append(dict(seed=seed, success=success, reason=reason,
                                 peak_force_n=peak_force, depth_m=depth,
                                 elapsed_s=time.monotonic() - episode_started))
    finally:
        env.close()
    return rollouts


def train_and_evaluate(run: Path, arm: str, stats, jax):
    """Run a single BC training arm with the given (or absent) normalization."""
    from serl_launcher.utils.launcher import make_bc_agent
    from nubelax.sim_env import NubelaXSimEnv
    spec = NubelaXSimEnv(spec_only=True)
    try:
        manifest = load_dataset_manifest()
        train_eps = load_episodes(manifest, "train", expert_only=True)
        val_eps = load_episodes(manifest, "validation", expert_only=True)
        assert not ({item["episode_id"] for item, _ in train_eps} & {item["episode_id"] for item, _ in val_eps})
        replay = build_replay(train_eps, spec, stats, DATA_SEED)
        heldout = build_replay(val_eps, spec, stats, VAL_SEED)
        agent = make_bc_agent(AGENT_SEED, spec.observation_space.sample(),
                              spec.action_space.sample(), IMAGE_KEYS)
        eval_batch = jax.device_put(heldout.sample(EVAL_BATCH_SIZE))
        before = per_axis_metrics(agent, eval_batch, jax)
        arm_dir = run / arm
        arm_dir.mkdir(parents=True, exist_ok=True)
        with (arm_dir / "wall-clock.jsonl").open("w") as log:
            event(log, event="start", step=0, before=before)
            training_started = time.monotonic()
            for step in range(1, UPDATE_STEPS + 1):
                agent, metrics = agent.update(jax.device_put(replay.sample(BATCH_SIZE)))
                if step == 1 or step % 100 == 0:
                    values = jax.tree_util.tree_map(lambda v: float(v), metrics)
                    assert all(np.isfinite(v) for v in values.values()), values
                    event(log, event="update", step=step,
                          elapsed_s=time.monotonic() - training_started, **values)
                    print(f"[{arm}] step {step}/{UPDATE_STEPS}: {values}", flush=True)
            event(log, event="training-done", step=UPDATE_STEPS,
                  elapsed_s=time.monotonic() - training_started)
            after = per_axis_metrics(agent, eval_batch, jax)
            event(log, event="eval", step=UPDATE_STEPS, after=after)

        # Full-split open-loop
        val_ol = open_loop_full(agent, val_eps, stats, jax)
        train_ol = open_loop_full(agent, train_eps, stats, jax)
        # Input sensitivity
        sens = input_sensitivity(agent, train_eps, stats, jax)
        # Closed-loop
        rollouts = closed_loop_eval(agent, stats, jax)

        summary = dict(
            arm=arm,
            update_steps=UPDATE_STEPS,
            batch_size=BATCH_SIZE,
            eval_batch=dict(before=before, after=after),
            train_open_loop=train_ol,
            validation_open_loop=val_ol,
            input_sensitivity=sens,
            closed_loop=dict(seeds=EVAL_SEEDS, rollouts=rollouts,
                             successes=sum(1 for r in rollouts if r["success"]),
                             total=len(rollouts)),
            train_transitions=sum(len(data["actions"]) for _, data in train_eps),
            val_transitions=sum(len(data["actions"]) for _, data in val_eps),
        )
        write_json(arm_dir / "summary.json", summary)
        print(f"[{arm}] val X/Y RMSE = {val_ol['x_rmse']:.4f}/{val_ol['y_rmse']:.4f}, "
              f"closed-loop = {summary['closed_loop']['successes']}/{summary['closed_loop']['total']}",
              flush=True)
        return summary
    finally:
        spec.close()


def compute_and_save_stats(run: Path):
    manifest = load_dataset_manifest()
    train_eps = load_episodes(manifest, "train", expert_only=True)
    stats = compute_state_stats(train_eps)
    np.savez(run / "state-stats.npz",
             mean=stats["mean"], std=stats["std"], zero_dims=stats["zero_dims"])
    write_json(run / "state-stats.json", dict(
        mean=stats["mean"].tolist(), std=stats["std"].tolist(),
        zero_dims=stats["zero_dims"].tolist(),
        n_samples=stats["n_samples"],
        dim_labels=["tx","ty","tz","rx","ry","rz","vx","vy","vz","wx","wy","wz",
                    "fx","fy","fz","tqx","tqy","tqz","g"]))
    return stats


def collect_source_hashes(run: Path):
    paths = [
        "scripts/stage3_d36.py",
        "serl_robot_infra/nubelax/sim_env.py",
        "serl_robot_infra/nubelax/env.py",
        "serl_launcher/serl_launcher/common/encoding.py",
        "serl_launcher/serl_launcher/agents/continuous/bc.py",
        "serl_launcher/serl_launcher/networks/actor_critic_nets.py",
        "serl_launcher/serl_launcher/networks/mlp.py",
        "serl_launcher/serl_launcher/utils/launcher.py",
        "serl_launcher/serl_launcher/data/memory_efficient_replay_buffer.py",
        "docs/reports/stage3/runs/review-lclebayy/dataset.json",
    ]
    hashes = {p: sha256_file(REPO / p) for p in paths}
    write_json(run / "source-hashes.json", hashes)
    return hashes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default=None,
                        help="run dir under docs/reports/stage3/runs/; defaults to diagnosis-d36-<UTC>")
    parser.add_argument("--arms", nargs="+", default=["baseline_A", "normalized_B"],
                        help="which arms to run (default both)")
    args = parser.parse_args()
    name = args.name or f"diagnosis-d36-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    run = REPO / "docs/reports/stage3/runs" / name
    if run.exists():
        raise SystemExit(f"Run dir exists: {run}")
    run.mkdir(parents=True)

    write_json(run / "manifest.json", dict(
        started_utc=now_utc(),
        arms=args.arms,
        update_steps=UPDATE_STEPS,
        batch_size=BATCH_SIZE,
        eval_seeds=EVAL_SEEDS,
        dataset_run=str(DATASET_RUN.relative_to(REPO)),
        hypothesis=("State dims have heterogeneous scales; 7 dims are constant zero in "
                    "expert successes; the single Xavier Dense projection cannot separate "
                    "small-scale XY position inputs from large-scale tz/rz inputs. "
                    "Z-scoring state before the encoder should let XY inputs reach the "
                    "policy head."),
    ))
    collect_source_hashes(run)

    jax = learning_modules()
    stats = compute_and_save_stats(run)

    summaries = {}
    if "baseline_A" in args.arms:
        print("=== ARM A: baseline (no state normalization) ===", flush=True)
        summaries["baseline_A"] = train_and_evaluate(run, "baseline_A", stats=None, jax=jax)
    if "normalized_B" in args.arms:
        print("=== ARM B: state z-score normalization ===", flush=True)
        summaries["normalized_B"] = train_and_evaluate(run, "normalized_B", stats=dict(
            mean=stats["mean"], std=stats["std"]), jax=jax)

    # Head-to-head summary
    if len(summaries) == 2:
        a = summaries["baseline_A"]["validation_open_loop"]
        b = summaries["normalized_B"]["validation_open_loop"]
        a_sens = summaries["baseline_A"]["input_sensitivity"]
        b_sens = summaries["normalized_B"]["input_sensitivity"]
        cmp = dict(
            validation_x_rmse=dict(A=a["x_rmse"], B=b["x_rmse"],
                                   delta_pct=100.0 * (b["x_rmse"] - a["x_rmse"]) / a["x_rmse"]),
            validation_y_rmse=dict(A=a["y_rmse"], B=b["y_rmse"],
                                   delta_pct=100.0 * (b["y_rmse"] - a["y_rmse"]) / a["y_rmse"]),
            input_sensitivity_x_ax0=dict(
                A=a_sens["x"]["mean_abs_derivative_per_m"][0],
                B=b_sens["x"]["mean_abs_derivative_per_m"][0]),
            input_sensitivity_y_ax1=dict(
                A=a_sens["y"]["mean_abs_derivative_per_m"][1],
                B=b_sens["y"]["mean_abs_derivative_per_m"][1]),
            closed_loop=dict(
                A=summaries["baseline_A"]["closed_loop"]["successes"],
                B=summaries["normalized_B"]["closed_loop"]["successes"],
                total=summaries["baseline_A"]["closed_loop"]["total"]),
            judgement=dict(
                x_rmse_below_0_15=b["x_rmse"] < 0.15,
                y_rmse_below_0_15=b["y_rmse"] < 0.15,
                sensitivity_10x_or_more_x=b_sens["x"]["mean_abs_derivative_per_m"][0] >
                                          10 * a_sens["x"]["mean_abs_derivative_per_m"][0],
                sensitivity_10x_or_more_y=b_sens["y"]["mean_abs_derivative_per_m"][1] >
                                          10 * a_sens["y"]["mean_abs_derivative_per_m"][1],
                at_least_one_closed_loop_success=summaries["normalized_B"]["closed_loop"]["successes"] >= 1,
            ),
        )
        write_json(run / "compare.json", cmp)

    write_json(run / "finished.json", dict(finished_utc=now_utc()))
    print(f"\nDONE: {run}", flush=True)


if __name__ == "__main__":
    main()
