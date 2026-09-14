"""D3.8: 30000-step training with periodic checkpoint evaluation.

From D3.7 findings: training exhibited a U-shaped RMSE curve — validation
Y RMSE bottomed at 0.094 around step 1000 then rose to 0.185 by step
10000, while closed-loop success at the step-10000 checkpoint reached
6/20.  RMSE alone does not predict closed-loop success, so this run
evaluates every 5000-step checkpoint on the full 20-seed suite instead
of guessing which point is best.

Single-variable design (relative to D3.7):
  UPDATE_STEPS 10000 -> 30000
  Save checkpoints at steps 5000, 10000, 15000, 20000, 25000, 30000
  Evaluate each checkpoint on: train/val open-loop RMSE (full split),
  input sensitivity dA/dstate, 20-seed closed-loop with success/depth/
  peak-force.

Everything else identical to D3.6/D3.7: network, optimizer, batch=16,
seeds (agent=0, data=4, val=5), z-score state normalization from
training expert-success states, evaluation seeds 10000..10019.

Pre-registered judgement:
  DIRECT: does any checkpoint exceed D3.7's 6/20 closed-loop successes?
  DIAGNOSTIC: does the U-shape reproduce, and at what step does it turn?
              At what step does closed-loop success peak?
  RMSE targets are informational this round; the primary signal is
  closed-loop success as a function of training step.

Progress logging every 500 steps (frozen batches, ~free) tracks the
train/val RMSE trajectory to catch divergence or additional turning
points that fall between 5000-step evaluation checkpoints.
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
UPDATE_STEPS = 30000
CHECKPOINT_STEPS = (5000, 10000, 15000, 20000, 25000, 30000)
BATCH_SIZE = 16
DATA_SEED = 4
VAL_SEED = 5
AGENT_SEED = 0
EVAL_BATCH_SIZE = 256
PROGRESS_EVERY = 500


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
        with np.load(DATASET_RUN / item["path"], allow_pickle=False) as archive:
            result.append((item, {key: archive[key] for key in archive.files}))
    if not result:
        raise RuntimeError(f"No episodes in split={split} expert_only={expert_only}")
    return result


def compute_state_stats(episodes):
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
    return dict(mse=float(np.mean(err ** 2)),
                per_axis_rmse=np.sqrt((err ** 2).mean(axis=0)).tolist())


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


def save_checkpoint(directory: Path, state, step):
    """Save agent.state under its own directory to preserve all snapshots."""
    from flax.training import checkpoints
    directory.mkdir(parents=True, exist_ok=True)
    checkpoints.save_checkpoint(str(directory.resolve()), state, step=step, keep=1)


def restore_checkpoint(directory: Path, initial_state, expected_step: int):
    from flax.training import checkpoints
    restored = checkpoints.restore_checkpoint(str(directory.resolve()), initial_state)
    assert int(restored.step) == expected_step, (int(restored.step), expected_step)
    return restored


def evaluate_checkpoint(agent, stats, jax, train_eps, val_eps, tag: str):
    """Run open-loop + sensitivity + closed-loop on the given agent state."""
    print(f"[d38] eval {tag}: open-loop val ...", flush=True)
    val_ol = open_loop_full(agent, val_eps, stats)
    print(f"[d38] eval {tag}: open-loop train ...", flush=True)
    train_ol = open_loop_full(agent, train_eps, stats)
    print(f"[d38] eval {tag}: input sensitivity ...", flush=True)
    sens = input_sensitivity(agent, train_eps, stats)
    print(f"[d38] eval {tag}: closed-loop 20 seeds ...", flush=True)
    rollouts = closed_loop_eval(agent, stats, jax)
    successes = sum(1 for r in rollouts if r["success"])
    print(f"[d38] eval {tag}: closed-loop = {successes}/{len(rollouts)}  "
          f"val X/Y = {val_ol['x_rmse']:.4f}/{val_ol['y_rmse']:.4f}", flush=True)
    return dict(
        tag=tag,
        train_open_loop=train_ol,
        validation_open_loop=val_ol,
        input_sensitivity=sens,
        closed_loop=dict(seeds=EVAL_SEEDS, rollouts=rollouts,
                         successes=successes, total=len(rollouts)),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default=None)
    parser.add_argument("--steps", type=int, default=UPDATE_STEPS)
    args = parser.parse_args()
    name = args.name or f"diagnosis-d38-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    run = REPO / "docs/reports/stage3/runs" / name
    if run.exists():
        raise SystemExit(f"Run dir exists: {run}")
    run.mkdir(parents=True)

    steps = args.steps
    checkpoints_wanted = tuple(s for s in CHECKPOINT_STEPS if s <= steps)
    write_json(run / "manifest.json", dict(
        started_utc=now_utc(),
        update_steps=steps,
        checkpoint_steps=list(checkpoints_wanted),
        batch_size=BATCH_SIZE,
        eval_seeds=EVAL_SEEDS,
        dataset_run=str(DATASET_RUN.relative_to(REPO)),
        parent_experiment="diagnosis-d37-20260911T070110Z",
        single_variable_change=("UPDATE_STEPS 10000 -> 30000; evaluate every 5000-step "
                                "checkpoint on train/val open-loop + input sensitivity + "
                                "20-seed closed-loop"),
        hypothesis=("D3.7 exhibited a U-shaped RMSE curve peaking around step 1000 and "
                    "still returned 6/20 closed-loop successes at step 10000. Longer "
                    "training with dense checkpointing lets us see whether closed-loop "
                    "success continues to rise, stalls, or falls, and pinpoints the "
                    "optimal step without further re-training."),
    ))
    paths = [
        "scripts/stage3_d38.py",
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
        initial_state = agent.state
        train_eval_batch = jax.device_put(replay.sample(EVAL_BATCH_SIZE))
        val_eval_batch = jax.device_put(heldout.sample(EVAL_BATCH_SIZE))

        checkpoints_root = run / "checkpoints"
        progress_log = []
        checkpoint_paths = {}

        with (run / "wall-clock.jsonl").open("w") as log:
            event(log, event="start", step=0,
                  before_train=per_axis_metrics_on_batch(agent, train_eval_batch),
                  before_val=per_axis_metrics_on_batch(agent, val_eval_batch))
            training_started = time.monotonic()
            for step in range(1, steps + 1):
                agent, metrics = agent.update(jax.device_put(replay.sample(BATCH_SIZE)))
                if step == 1 or step % 100 == 0:
                    values = jax.tree_util.tree_map(lambda v: float(v), metrics)
                    assert all(np.isfinite(v) for v in values.values()), values
                if step == 1 or step % PROGRESS_EVERY == 0:
                    t = per_axis_metrics_on_batch(agent, train_eval_batch)
                    v = per_axis_metrics_on_batch(agent, val_eval_batch)
                    entry = dict(step=step,
                                 train_x_rmse=t["per_axis_rmse"][0],
                                 train_y_rmse=t["per_axis_rmse"][1],
                                 val_x_rmse=v["per_axis_rmse"][0],
                                 val_y_rmse=v["per_axis_rmse"][1],
                                 train_mse=t["mse"], val_mse=v["mse"],
                                 elapsed_s=time.monotonic() - training_started)
                    progress_log.append(entry)
                    event(log, event="progress", **entry)
                    if step % 2500 == 0 or step == 1:
                        print(f"[d38] step {step}/{steps}: "
                              f"train X/Y={t['per_axis_rmse'][0]:.4f}/{t['per_axis_rmse'][1]:.4f}  "
                              f"val X/Y={v['per_axis_rmse'][0]:.4f}/{v['per_axis_rmse'][1]:.4f}",
                              flush=True)
                if step in checkpoints_wanted:
                    ckpt_dir = checkpoints_root / f"step-{step:05d}"
                    save_checkpoint(ckpt_dir, agent.state, step)
                    checkpoint_paths[step] = str(ckpt_dir.relative_to(REPO))
                    event(log, event="checkpoint-saved", step=step,
                          dir=checkpoint_paths[step])
                    print(f"[d38] saved checkpoint step={step} -> {ckpt_dir}", flush=True)
            event(log, event="training-done", step=steps,
                  elapsed_s=time.monotonic() - training_started)

        # Evaluate each saved checkpoint
        evaluations = {}
        for ckpt_step in checkpoints_wanted:
            ckpt_dir = checkpoints_root / f"step-{ckpt_step:05d}"
            restored = restore_checkpoint(ckpt_dir, initial_state, ckpt_step)
            eval_agent = agent.replace(state=restored)
            evaluations[ckpt_step] = evaluate_checkpoint(
                eval_agent, stats, jax, train_eps, val_eps,
                tag=f"step-{ckpt_step:05d}")
            write_json(run / f"eval-step-{ckpt_step:05d}.json", evaluations[ckpt_step])

        summary = dict(
            update_steps=steps,
            checkpoint_steps=list(checkpoints_wanted),
            batch_size=BATCH_SIZE,
            train_transitions=sum(len(data["actions"]) for _, data in train_eps),
            val_transitions=sum(len(data["actions"]) for _, data in val_eps),
            progress=progress_log,
            evaluations={str(k): v for k, v in evaluations.items()},
            best_by_closed_loop=max(evaluations.items(),
                                    key=lambda kv: kv[1]["closed_loop"]["successes"])[0],
            best_by_val_y=min(evaluations.items(),
                              key=lambda kv: kv[1]["validation_open_loop"]["y_rmse"])[0],
        )
        write_json(run / "summary.json", summary)
        print("\n=== D3.8 CHECKPOINT COMPARISON ===", flush=True)
        print(f"{'step':>6s}  {'val_X':>7s}  {'val_Y':>7s}  {'closed':>7s}", flush=True)
        for step, ev in evaluations.items():
            print(f"{step:>6d}  {ev['validation_open_loop']['x_rmse']:>7.4f}  "
                  f"{ev['validation_open_loop']['y_rmse']:>7.4f}  "
                  f"{ev['closed_loop']['successes']:>3d}/20", flush=True)
        print(f"best closed-loop @ step {summary['best_by_closed_loop']}", flush=True)
        print(f"best val Y RMSE @ step {summary['best_by_val_y']}", flush=True)

    finally:
        spec.close()

    write_json(run / "finished.json", dict(finished_utc=now_utc()))
    print(f"\nDONE: {run}", flush=True)


if __name__ == "__main__":
    main()
