"""D3.7: extended training budget with state normalization.

Single-variable change from D3.6 arm B:
  UPDATE_STEPS: 1000 -> 10000

Everything else identical: network, optimizer, batch size, seeds, dataset,
z-score normalization from training expert-success states, evaluation
seeds 10000..10019.  This is the training-budget arm suggested by the
D3.6 report as the one improvement backed by direct evidence
(training X RMSE 0.183 > 0.05 target, average of 1 mini-batch view per
transition at 1000 steps).

Judgement (pre-registered):
  PASS: training X RMSE < 0.05 AND validation X RMSE < 0.10 AND
        train/val gap does not widen severely (val < train + 0.05) AND
        at least one of the 20 closed-loop seeds succeeds.
  FAIL: any of the above missing.  Do NOT bundle in further changes.

Progress monitoring (informational, not a stop condition):
  Every 500 steps, log per-axis train RMSE on a fixed evaluation batch
  and validation RMSE on the held-out set.  This lets us see whether
  X RMSE is still descending or has plateaued.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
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
IMAGE_KEYS = ("wrist_1", "wrist_2")
EVAL_SEEDS = list(range(10000, 10020))
UPDATE_STEPS = 10000
BATCH_SIZE = 16
DATA_SEED = 4
VAL_SEED = 5
AGENT_SEED = 0
EVAL_BATCH_SIZE = 256
PROGRESS_EVERY = 500  # per-axis RMSE on fixed batches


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
    """Mean/std over training-split expert-success states (identical to D3.6)."""
    rows = []
    for _item, data in episodes:
        state = data["state"]
        if state.ndim == 3:
            state = state[:, 0, :]
        rows.append(state[:-1])
    all_state = np.concatenate(rows, axis=0).astype(np.float64)
    mean = all_state.mean(axis=0)
    std = all_state.std(axis=0)
    zero_dims = std < 1e-8
    std_safe = np.where(zero_dims, 1.0, std)
    return dict(mean=mean.astype(np.float32), std=std_safe.astype(np.float32),
                zero_dims=zero_dims.astype(bool), n_samples=int(all_state.shape[0]))


def normalize_observation(obs, stats):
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


def per_axis_metrics_on_batch(agent, batch):
    dist = agent.state.apply_fn({"params": agent.state.params}, batch["observations"],
                                temperature=1.0, name="actor")
    predicted = np.asarray(dist.mode())
    target = np.asarray(batch["actions"])
    err = predicted - target
    per_axis_rmse = np.sqrt((err ** 2).mean(axis=0)).tolist()
    per_axis_mae = np.abs(err).mean(axis=0).tolist()
    return dict(mse=float(np.mean(err ** 2)), per_axis_rmse=per_axis_rmse,
                per_axis_mae=per_axis_mae)


def open_loop_full(agent, episodes, stats):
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


def input_sensitivity(agent, episodes, stats, delta=0.001, max_frames=1440):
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
        arr = np.stack(grads[axis_name], axis=0)
        result[axis_name] = dict(mean_derivative_per_m=arr.mean(axis=0).tolist(),
                                 mean_abs_derivative_per_m=np.abs(arr).mean(axis=0).tolist())
    return result


def closed_loop_eval(agent, stats, jax):
    from nubelax.sim_env import NubelaXSimEnv
    env = NubelaXSimEnv()
    rollouts = []
    try:
        warm = env.observation_space.sample()
        jax.block_until_ready(agent.sample_actions(normalize_observation(warm, stats), argmax=True))
        for seed in EVAL_SEEDS:
            obs, _ = env.reset(seed=seed)
            episode_started = time.monotonic()
            success = False
            reason = "not_started"
            peak_force = 0.0
            depth = 0.0
            steps_taken = 0
            for _ in range(env.max_episode_steps):
                action = np.asarray(agent.sample_actions(normalize_observation(obs, stats), argmax=True))
                obs, reward, term, trunc, info = env.step(action)
                steps_taken += 1
                success = bool(reward)
                reason = info["termination_reason"]
                peak_force = float(info["peak_force_n"])
                depth = float(info["insertion_depth_m"])
                if term or trunc:
                    break
            rollouts.append(dict(seed=seed, success=success, reason=reason,
                                 peak_force_n=peak_force, depth_m=depth, steps=steps_taken,
                                 elapsed_s=time.monotonic() - episode_started))
    finally:
        env.close()
    return rollouts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default=None)
    parser.add_argument("--steps", type=int, default=UPDATE_STEPS)
    args = parser.parse_args()
    name = args.name or f"diagnosis-d37-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    run = REPO / "docs/reports/stage3/runs" / name
    if run.exists():
        raise SystemExit(f"Run dir exists: {run}")
    run.mkdir(parents=True)

    steps = args.steps
    write_json(run / "manifest.json", dict(
        started_utc=now_utc(),
        update_steps=steps,
        batch_size=BATCH_SIZE,
        eval_seeds=EVAL_SEEDS,
        dataset_run=str(DATASET_RUN.relative_to(REPO)),
        parent_experiment="diagnosis-d36-20260910T110704Z (arm B)",
        single_variable_change="UPDATE_STEPS 1000 -> 10000",
        hypothesis=("At 1000 steps each demo transition is seen ~1 time on average and "
                    "training X RMSE is still 0.183 > target 0.05. Extending to 10000 "
                    "steps gives ~10 views per transition; expect training RMSE to reach "
                    "target if capacity/architecture is not the bottleneck."),
    ))

    # source hashes
    paths = [
        "scripts/stage3_d37.py",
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
    write_json(run / "source-hashes.json", {p: sha256_file(REPO / p) for p in paths})

    jax = learning_modules()
    from serl_launcher.utils.launcher import make_bc_agent
    from nubelax.sim_env import NubelaXSimEnv

    spec = NubelaXSimEnv(spec_only=True)
    try:
        manifest = load_dataset_manifest()
        train_eps = load_episodes(manifest, "train", expert_only=True)
        val_eps = load_episodes(manifest, "validation", expert_only=True)
        assert not ({item["episode_id"] for item, _ in train_eps} & {item["episode_id"] for item, _ in val_eps})
        stats = compute_state_stats(train_eps)
        np.savez(run / "state-stats.npz",
                 mean=stats["mean"], std=stats["std"], zero_dims=stats["zero_dims"])
        write_json(run / "state-stats.json", dict(
            mean=stats["mean"].tolist(), std=stats["std"].tolist(),
            zero_dims=stats["zero_dims"].tolist(),
            n_samples=stats["n_samples"],
            dim_labels=["tx","ty","tz","rx","ry","rz","vx","vy","vz","wx","wy","wz",
                        "fx","fy","fz","tqx","tqy","tqz","g"]))

        replay = build_replay(train_eps, spec, stats, DATA_SEED)
        heldout = build_replay(val_eps, spec, stats, VAL_SEED)
        agent = make_bc_agent(AGENT_SEED, spec.observation_space.sample(),
                              spec.action_space.sample(), IMAGE_KEYS)

        # Fixed batches for progress monitoring (frozen throughout training)
        train_eval_batch = jax.device_put(replay.sample(EVAL_BATCH_SIZE))
        val_eval_batch = jax.device_put(heldout.sample(EVAL_BATCH_SIZE))

        before_train = per_axis_metrics_on_batch(agent, train_eval_batch)
        before_val = per_axis_metrics_on_batch(agent, val_eval_batch)

        progress_log = []
        with (run / "wall-clock.jsonl").open("w") as log:
            event(log, event="start", step=0, before_train=before_train, before_val=before_val)
            training_started = time.monotonic()
            for step in range(1, steps + 1):
                agent, metrics = agent.update(jax.device_put(replay.sample(BATCH_SIZE)))
                if step == 1 or step % 100 == 0:
                    values = jax.tree_util.tree_map(lambda v: float(v), metrics)
                    assert all(np.isfinite(v) for v in values.values()), values
                if step == 1 or step % PROGRESS_EVERY == 0:
                    t_metrics = per_axis_metrics_on_batch(agent, train_eval_batch)
                    v_metrics = per_axis_metrics_on_batch(agent, val_eval_batch)
                    entry = dict(step=step,
                                 train_x_rmse=t_metrics["per_axis_rmse"][0],
                                 train_y_rmse=t_metrics["per_axis_rmse"][1],
                                 val_x_rmse=v_metrics["per_axis_rmse"][0],
                                 val_y_rmse=v_metrics["per_axis_rmse"][1],
                                 train_mse=t_metrics["mse"], val_mse=v_metrics["mse"],
                                 elapsed_s=time.monotonic() - training_started)
                    progress_log.append(entry)
                    event(log, event="progress", **entry)
                    print(f"[d37] step {step}/{steps}: "
                          f"train X/Y={t_metrics['per_axis_rmse'][0]:.4f}/{t_metrics['per_axis_rmse'][1]:.4f}  "
                          f"val X/Y={v_metrics['per_axis_rmse'][0]:.4f}/{v_metrics['per_axis_rmse'][1]:.4f}",
                          flush=True)
            event(log, event="training-done", step=steps,
                  elapsed_s=time.monotonic() - training_started)

        # Full split open-loop
        print("[d37] full-split open-loop ...", flush=True)
        val_ol = open_loop_full(agent, val_eps, stats)
        train_ol = open_loop_full(agent, train_eps, stats)
        # Input sensitivity
        print("[d37] input sensitivity ...", flush=True)
        sens = input_sensitivity(agent, train_eps, stats)
        # Closed-loop
        print("[d37] closed-loop 20 seeds ...", flush=True)
        rollouts = closed_loop_eval(agent, stats, jax)
        successes = sum(1 for r in rollouts if r["success"])

        gap_x = val_ol["x_rmse"] - train_ol["x_rmse"]
        gap_y = val_ol["y_rmse"] - train_ol["y_rmse"]

        summary = dict(
            update_steps=steps, batch_size=BATCH_SIZE,
            train_open_loop=train_ol,
            validation_open_loop=val_ol,
            input_sensitivity=sens,
            closed_loop=dict(seeds=EVAL_SEEDS, rollouts=rollouts,
                             successes=successes, total=len(rollouts)),
            progress=progress_log,
            train_transitions=sum(len(data["actions"]) for _, data in train_eps),
            val_transitions=sum(len(data["actions"]) for _, data in val_eps),
            train_val_gap=dict(x=gap_x, y=gap_y),
            judgement=dict(
                train_x_below_0_05=train_ol["x_rmse"] < 0.05,
                train_y_below_0_05=train_ol["y_rmse"] < 0.05,
                val_x_below_0_10=val_ol["x_rmse"] < 0.10,
                val_y_below_0_10=val_ol["y_rmse"] < 0.10,
                gap_x_moderate=gap_x < 0.05,
                gap_y_moderate=gap_y < 0.05,
                at_least_one_closed_loop_success=successes >= 1,
            ),
        )
        write_json(run / "summary.json", summary)
        print(f"\n[d37] train X/Y = {train_ol['x_rmse']:.4f}/{train_ol['y_rmse']:.4f}",
              flush=True)
        print(f"[d37] val   X/Y = {val_ol['x_rmse']:.4f}/{val_ol['y_rmse']:.4f}", flush=True)
        print(f"[d37] gap   X/Y = {gap_x:+.4f}/{gap_y:+.4f}", flush=True)
        print(f"[d37] closed-loop = {successes}/{len(rollouts)}", flush=True)
    finally:
        spec.close()

    write_json(run / "finished.json", dict(finished_utc=now_utc()))
    print(f"\nDONE: {run}", flush=True)


if __name__ == "__main__":
    main()
