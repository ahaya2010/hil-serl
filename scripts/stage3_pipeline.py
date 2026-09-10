"""Collect real MuJoCo trajectories and train the repository's offline models."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ["WANDB_MODE"] = "disabled"

import cv2
import numpy as np

from nubelax.sim_env import NubelaXSimEnv, scripted_action

IMAGE_KEYS = ("wrist_1", "wrist_2")


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def event(handle, **fields):
    handle.write(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),
                                  monotonic_s=time.monotonic(), **fields)) + "\n")
    handle.flush()


def collect(run, count):
    episodes = run / "episodes"
    episodes.mkdir()
    previews = run / "previews"
    previews.mkdir()
    env = NubelaXSimEnv()
    (run / "model.xml").write_text(env.model_xml)
    manifest = dict(schema="nubelax-mujoco-v1", action_frame="base", action_rotation="rotvec",
                    image_encoding="BGR uint8", state_fields=["pose6", "velocity6", "force3", "torque3", "gripper1"],
                    action_scale=env.scale.tolist(), success_depth_m=env.success_depth,
                    force_limit_n=env.force_limit, episodes=[])
    started = time.monotonic()
    try:
        for index in range(count):
            expert = index % 6 != 0
            obs, reset_info = env.reset(seed=index)
            obs_rows = {key: [obs[key][0]] for key in obs}
            actions, rewards, dones, masks = [], [], [], []
            video = None
            if index in (0, 1, 2):
                video = cv2.VideoWriter(str(previews / f"episode_{index}.mp4"),
                                        cv2.VideoWriter_fourcc(*"mp4v"), 20, (256, 128))
                if not video.isOpened():
                    raise RuntimeError("Video encoder unavailable")
                cv2.imwrite(str(previews / f"episode_{index}_initial.png"),
                            np.concatenate([obs[key][0] for key in IMAGE_KEYS], axis=1))
            episode_path = episodes / f"episode_{index:04d}"
            with episode_path.with_suffix(".jsonl").open("w") as audit:
                event(audit, event="reset", **reset_info, controller="scripted_expert" if expert else "scripted_failure",
                      split="validation" if index % 5 == 0 else "train", calibration_id="sim-none")
                for step in range(env.max_episode_steps):
                    proposed = scripted_action(obs) if expert else np.array([0., 0., -1., 0., 0., 0.], np.float32)
                    next_obs, reward, term, trunc, info = env.step(proposed)
                    for key in obs_rows:
                        obs_rows[key].append(next_obs[key][0])
                    actions.append(info["executed_action"])
                    rewards.append(reward)
                    dones.append(term or trunc)
                    masks.append(float(not term))
                    event(audit, event="step", step=step, episode_id=env.episode_id,
                          proposed_action=proposed.tolist(), executed_action=info["executed_action"].tolist(),
                          state=next_obs["state"][0].tolist(), reward=reward, terminated=term, truncated=trunc,
                          termination_reason=info["termination_reason"], insertion_depth_m=info["insertion_depth_m"],
                          peak_force_n=info["peak_force_n"], sim_time_s=info["sim_time_s"],
                          observation_timestamp_ns=info["observation_timestamp_ns"])
                    if video:
                        video.write(np.concatenate([next_obs[key][0] for key in IMAGE_KEYS], axis=1))
                    obs = next_obs
                    if term or trunc:
                        break
                event(audit, event="end", reason=info["termination_reason"])
            if video:
                video.release()
                cv2.imwrite(str(previews / f"episode_{index}_final.png"),
                            np.concatenate([obs[key][0] for key in IMAGE_KEYS], axis=1))
            np.savez_compressed(episode_path.with_suffix(".npz"),
                                **{key: np.stack(values) for key, values in obs_rows.items()},
                                actions=np.asarray(actions, np.float32), rewards=np.asarray(rewards, np.float32),
                                dones=np.asarray(dones, bool), masks=np.asarray(masks, np.float32))
            manifest["episodes"].append(dict(index=index, seed=index, episode_id=env.episode_id,
                path=str(episode_path.with_suffix(".npz").relative_to(run)),
                split="validation" if index % 5 == 0 else "train", expert=expert,
                transitions=len(actions), success=bool(rewards[-1]), reason=info["termination_reason"],
                peak_force_n=info["peak_force_n"], randomization=env.randomization.copy()))
            if (index + 1) % 20 == 0:
                print(f"Collected {index+1}/{count} episodes in {time.monotonic()-started:.1f}s", flush=True)
            write_json(run / "dataset.json", manifest)
    finally:
        env.close()
    summary = dict(episodes=count, transitions=sum(x["transitions"] for x in manifest["episodes"]),
                   successes=sum(x["success"] for x in manifest["episodes"]),
                   failures=sum(not x["success"] for x in manifest["episodes"]),
                   contact_episodes=sum(x["peak_force_n"] > 0.1 for x in manifest["episodes"]),
                   elapsed_seconds=time.monotonic()-started)
    assert summary["successes"] >= 250 and summary["failures"] > 0 and summary["contact_episodes"] > 0, summary
    write_json(run / "collection.json", summary)


def load_episodes(run, split, expert_only=False):
    manifest = json.loads((run / "dataset.json").read_text())
    result = []
    for item in manifest["episodes"]:
        if item["split"] != split or (expert_only and (not item["expert"] or not item["success"])):
            continue
        with np.load(run / item["path"], allow_pickle=False) as archive:
            result.append((item, {key: archive[key] for key in archive.files}))
    if not result:
        raise ValueError(f"No usable {split} episodes")
    return result


def observation(episode, index):
    return {key: episode[key][index][None] for key in ("state", *IMAGE_KEYS)}


def replay_from(episodes, env, seed):
    from serl_launcher.data.memory_efficient_replay_buffer import MemoryEfficientReplayBuffer
    capacity = sum(len(data["actions"]) + 1 for _, data in episodes) + 1
    replay = MemoryEfficientReplayBuffer(env.observation_space, env.action_space, capacity,
                                        pixel_keys=IMAGE_KEYS)
    replay.seed(seed)
    for _, data in episodes:
        for index, action in enumerate(data["actions"]):
            replay.insert(dict(observations=observation(data, index), next_observations=observation(data, index+1),
                               actions=action, rewards=data["rewards"][index], dones=data["dones"][index],
                               masks=data["masks"][index]))
    return replay


def learning_modules():
    import tensorflow as tf
    tf.config.set_visible_devices([], "GPU")
    import jax
    if not any(device.platform == "gpu" for device in jax.devices()):
        raise RuntimeError("GPU is required for the stage-three training acceptance run")
    return jax


def checkpoint_roundtrip(directory, updated, initial, step):
    from flax.training import checkpoints
    import jax
    checkpoints.save_checkpoint(str(directory.resolve()), updated, step=step, keep=2)
    restored = checkpoints.restore_checkpoint(str(directory.resolve()), initial)
    assert int(restored.step) == step
    for left, right in zip(jax.tree_util.tree_leaves(updated), jax.tree_util.tree_leaves(restored)):
        np.testing.assert_array_equal(np.asarray(left), np.asarray(right))
    return restored


def bc(run, steps):
    jax = learning_modules()
    from serl_launcher.utils.launcher import make_bc_agent
    started = time.monotonic()
    spec = NubelaXSimEnv(spec_only=True)
    train = load_episodes(run, "train", expert_only=True)
    validation = load_episodes(run, "validation", expert_only=True)
    assert not ({item["episode_id"] for item, _ in train} & {item["episode_id"] for item, _ in validation})
    replay = replay_from(train, spec, 4)
    heldout = replay_from(validation, spec, 5)
    agent = make_bc_agent(0, spec.observation_space.sample(), spec.action_space.sample(), IMAGE_KEYS)
    initial = agent.state
    evaluation = jax.device_put(heldout.sample(256))
    before = float(np.mean(agent.get_debug_metrics(evaluation)["mse"]))
    training_started = time.monotonic()
    with (run / "bc-wall-clock.jsonl").open("w") as log:
        event(log, event="start", step=0, validation_mse=before)
        for step in range(1, steps + 1):
            agent, metrics = agent.update(jax.device_put(replay.sample(16)))
            if step == 1 or step % 50 == 0:
                values = jax.tree_util.tree_map(lambda value: float(value), metrics)
                assert all(np.isfinite(value) for value in values.values()), values
                event(log, event="update", step=step, elapsed_s=time.monotonic()-training_started, **values)
                print(f"BC {step}/{steps}: {values}", flush=True)
            if step % 500 == 0:
                checkpoint_roundtrip(run / "bc-checkpoints", agent.state, initial, step)
        restored = checkpoint_roundtrip(run / "bc-final", agent.state, initial, steps)
        agent = agent.replace(state=restored)
        after = float(np.mean(agent.get_debug_metrics(evaluation)["mse"]))
        event(log, event="restored", step=steps, validation_mse=after,
              elapsed_s=time.monotonic()-training_started)
    assert after < before, (before, after)
    rollout = []
    env = NubelaXSimEnv()
    try:
        # JIT before starting timed rollout.
        jax.block_until_ready(agent.sample_actions(spec.observation_space.sample(), argmax=True))
        for seed in range(10000, 10020):
            obs, _ = env.reset(seed=seed)
            episode_started = time.monotonic()
            for _ in range(env.max_episode_steps):
                action = np.asarray(agent.sample_actions(obs, argmax=True))
                obs, reward, term, trunc, info = env.step(action)
                if term or trunc:
                    break
            rollout.append(dict(seed=seed, success=bool(reward), reason=info["termination_reason"],
                                peak_force_n=info["peak_force_n"], elapsed_s=time.monotonic()-episode_started))
    finally:
        env.close()
        spec.close()
    write_json(run / "bc.json", dict(updates=steps, checkpoint_restored=True, validation_mse_before=before,
               validation_mse_after=after, train_episodes=len(train), validation_episodes=len(validation),
               train_transitions=sum(len(data["actions"]) for _, data in train),
               independent_rollouts=rollout, rollout_successes=sum(x["success"] for x in rollout),
               total_elapsed_s=time.monotonic()-started))


def classifier_arrays(episodes):
    rows = []
    labels = []
    row_ids = []
    for item, data in episodes:
        # Include all positive frames and diverse negatives, including the near-boundary frames.
        positive = np.flatnonzero(data["rewards"] > 0) + 1
        negative = np.flatnonzero(np.r_[0, data["rewards"]] == 0)
        chosen = np.unique(np.r_[negative[np.linspace(0, len(negative)-1, min(20, len(negative))).astype(int)],
                                 negative[-3:]])
        for index in np.r_[positive, chosen]:
            rows.append(observation(data, index))
            labels.append(int(index in positive))
            row_ids.append(dict(episode_id=item["episode_id"], frame=int(index)))
    arrays = {key: np.stack([row[key] for row in rows]) for key in rows[0]}
    return arrays, np.asarray(labels, np.float32)[:, None], row_ids


def classifier(run, steps):
    jax = learning_modules()
    import jax.numpy as jnp
    import optax
    from serl_launcher.networks.reward_classifier import create_classifier
    started = time.monotonic()
    train_episodes = load_episodes(run, "train")
    val_episodes = load_episodes(run, "validation")
    assert not ({row[0]["episode_id"] for row in train_episodes} & {row[0]["episode_id"] for row in val_episodes})
    train, labels, _ = classifier_arrays(train_episodes)
    validation, val_labels, val_ids = classifier_arrays(val_episodes)
    del train_episodes, val_episodes
    positive, negative = np.flatnonzero(labels[:, 0]), np.flatnonzero(labels[:, 0] == 0)
    assert len(positive) >= 200 and len(negative) >= 1000, (len(positive), len(negative))
    rng = np.random.default_rng(3)
    model = create_classifier(jax.random.PRNGKey(2), {key: value[:8] for key, value in train.items()}, IMAGE_KEYS)
    initial = model

    @jax.jit
    def update(state, obs, target, key):
        def loss_fn(params):
            logits = state.apply_fn({"params": params}, obs, train=True, rngs={"dropout": key})
            return optax.sigmoid_binary_cross_entropy(logits, target).mean()
        loss, grads = jax.value_and_grad(loss_fn)(state.params)
        return state.apply_gradients(grads=grads), loss

    @jax.jit
    def predict(state, obs):
        return jax.nn.sigmoid(state.apply_fn({"params": state.params}, obs, train=False))

    with (run / "classifier-wall-clock.jsonl").open("w") as log:
        for step in range(1, steps+1):
            indices = np.r_[rng.choice(positive, 4), rng.choice(negative, 4)]
            obs = jax.device_put({key: value[indices] for key, value in train.items()})
            model, loss = update(model, obs, jnp.asarray(labels[indices]), jax.random.PRNGKey(step))
            if step == 1 or step % 50 == 0:
                assert np.isfinite(float(loss))
                event(log, event="update", step=step, loss=float(loss), elapsed_s=time.monotonic()-started)
                print(f"Classifier {step}/{steps}: loss={float(loss):.4f}", flush=True)
        model = checkpoint_roundtrip(run / "classifier-checkpoints", model, initial, steps)
        event(log, event="restored", step=steps, elapsed_s=time.monotonic()-started)
    scores = []
    for start in range(0, len(val_labels), 32):
        batch = {key: value[start:start+32] for key, value in validation.items()}
        scores.extend(np.asarray(predict(model, jax.device_put(batch))).ravel().tolist())
    predicted, actual = np.asarray(scores) >= 0.5, val_labels[:, 0].astype(bool)
    tp, fp = int(np.sum(predicted & actual)), int(np.sum(predicted & ~actual))
    fn, tn = int(np.sum(~predicted & actual)), int(np.sum(~predicted & ~actual))
    predictions = [dict(**identity, label=int(label), probability=score)
                   for identity, label, score in zip(val_ids, actual, scores)]
    write_json(run / "classifier-validation.json", predictions)
    errors = np.flatnonzero(predicted != actual)[:8]
    for index in errors:
        image = np.concatenate([validation[key][index, 0] for key in IMAGE_KEYS], axis=1)
        cv2.imwrite(str(run / "previews" / f"classifier_error_{index}_label_{int(actual[index])}.png"), image)
    write_json(run / "classifier.json", dict(updates=steps, train_positive=len(positive), train_negative=len(negative),
        validation_positive=int(actual.sum()), validation_negative=int((~actual).sum()),
        precision=tp/max(tp+fp, 1), recall=tp/max(tp+fn, 1), accuracy=(tp+tn)/len(actual),
        confusion=dict(tp=tp, fp=fp, fn=fn, tn=tn), checkpoint_restored=True,
        threshold=0.5, split="by episode before sampling", elapsed_s=time.monotonic()-started))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("collect", "bc", "classifier"))
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=360)
    parser.add_argument("--bc-steps", type=int, default=1000)
    parser.add_argument("--classifier-steps", type=int, default=500)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    run.mkdir(parents=True, exist_ok=True)
    if args.stage == "collect":
        collect(run, args.episodes)
    elif args.stage == "bc":
        bc(run, args.bc_steps)
    else:
        classifier(run, args.classifier_steps)


if __name__ == "__main__":
    main()
