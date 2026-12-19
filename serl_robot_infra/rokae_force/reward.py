"""Wrist-only HIL-SERL success classifier. Split whole labelled trials first."""

import hashlib
import json
from pathlib import Path

import numpy as np

from .data import atomic_write, load


THRESHOLD = 0.85
FORMAT = "rokae-wrist-resnet10-v1"


def _drop_terminal_hold(data):
    """Trim a stationary HOLD suffix. Always keep the actual labelled image."""
    rgb = data["rgb"]
    first = len(rgb) - 1
    terminal = rgb[-1].astype(np.int16)
    while first and data["source"][first - 1] == "hold":
        if np.abs(rgb[first - 1] - terminal).mean() > 2.0:
            break
        first -= 1
    if first == len(rgb) - 1:
        return rgb
    return np.concatenate((rgb[:first], rgb[-1:]))


def _episodes(root, expected, seed, terminal_indices=None):
    groups = {True: [], False: []}
    backend = None
    seeds, trajectories = {}, {}
    for path in sorted((Path(root) / "labels").glob("*.npz")):
        meta, data = load(path, expected)
        if meta["kind"] != "labels" or meta["backend"] not in ("sim", "real"):
            raise ValueError("Reward training accepts explicitly labelled trials only")
        if backend is not None and meta["backend"] != backend:
            raise ValueError("Cannot combine simulation and hardware labels")
        backend = meta["backend"]
        if backend == "sim":
            scenario = meta["seed"]
            if scenario in seeds:
                raise ValueError(f"Repeated simulation seed: {seeds[scenario]} and {path.name}")
            seeds[scenario] = path.name
        rgb = data["rgb"]
        if terminal_indices is not None:
            terminal_indices[path.name] = len(rgb) - 1
        success = meta["outcome"] == "success"
        # Check both raw recordings and the sequences actually used for training.
        selected = _drop_terminal_hold(data) if backend == "real" and success else rgb
        for frames in (rgb, selected) if selected is not rgb else (rgb,):
            digest = hashlib.sha256(np.ascontiguousarray(frames)).digest()
            if digest in trajectories:
                raise ValueError(f"Duplicate RGB trajectory: {trajectories[digest]} and {path.name}")
            trajectories[digest] = path.name
        groups[success].append((path.name, selected))
    rng = np.random.default_rng(seed)
    train, test = [], []
    for success, trials in groups.items():
        if len(trials) < 2:
            raise ValueError("Need at least two successful and two unsuccessful label episodes")
        rng.shuffle(trials)
        cut = (len(trials) + 4) // 5
        for index, (name, rgb) in enumerate(trials):
            labels = np.zeros(len(rgb), dtype=bool)
            labels[-1] = success
            (test if index < cut else train).append((name, rgb, labels))
    return backend, train, test


def _qualifies(metrics):
    # Each labelled success contributes exactly one positive terminal frame.
    tp, fp, fn = metrics["tp"], metrics["fp"], metrics["fn"]
    return bool(tp + fn >= 10 and metrics["negative_episodes"] >= 10
                and metrics["tn"] >= 10 and fp == 0 and tp >= 0.9 * (tp + fn))


def _evaluate(episodes, scores, terminal_indices=None):
    truth = np.concatenate([labels for _, _, labels in episodes])
    if scores.shape != truth.shape or not np.isfinite(scores).all():
        raise ValueError("Invalid classifier output")
    detected = scores > THRESHOLD
    tp = int((detected & truth).sum())
    fp = int((detected & ~truth).sum())
    metrics = dict(
        tp=tp, fp=fp, fn=int((~detected & truth).sum()), tn=int((~detected & ~truth).sum()),
        precision=tp / max(1, tp + fp), recall=tp / max(1, int(truth.sum())),
        positive_episodes=int(truth.sum()), negative_episodes=len(episodes) - int(truth.sum()),
        false_positive_trials=[], review_frames=[],
    )
    offset = 0
    for name, _, labels in episodes:
        selected = detected[offset:offset + len(labels)]
        if (selected & ~labels).any():
            metrics["false_positive_trials"].append(name)
        for i in np.flatnonzero(selected != labels):
            index = int(i)
            if labels[i] and terminal_indices is not None:
                index = terminal_indices[name]
            metrics["review_frames"].append(dict(
                trial=name, rgb_index=index, error="fn" if labels[i] else "fp",
                probability=float(scores[offset + i]),
            ))
        offset += len(labels)
    return metrics


def export_review(root, output):
    """Export held-out mistakes locally, without changing any training labels."""
    import cv2
    from flax import serialization

    root, output = Path(root), Path(output)
    report = serialization.msgpack_restore((root / "reward.msgpack").read_bytes())["report"]
    output.mkdir(parents=True, exist_ok=False)
    index = []
    previous = None
    for i, row in enumerate(report["metrics"]["review_frames"]):
        name = row["trial"]
        if Path(name).name != name or name not in report["heldout_episodes"]:
            raise ValueError("Review frame outside the held-out label pool")
        if previous != name:
            _, data = load(root / "labels" / name, report["contract"])
            previous = name
        rgb = data["rgb"][row["rgb_index"]]
        ok, png = cv2.imencode(".png", rgb[..., ::-1])
        if not ok:
            raise RuntimeError("Failed to encode review frame")
        filename = f"{i:05d}-{row['error']}.png"
        atomic_write(output / filename, lambda stream: stream.write(png.tobytes()))
        index.append(dict(row, image=filename))
    body = json.dumps(index, indent=2).encode()
    atomic_write(output / "frames.json", lambda stream: stream.write(body))
    return index


def _init(seed):
    # Flax checkpoints can import TensorFlow. Keep the GPU available for JAX.
    import tensorflow as tf

    tf.config.set_visible_devices([], "GPU")
    import jax
    from serl_launcher.networks.reward_classifier import create_classifier

    sample = {"wrist": np.zeros((1, 1, 128, 128, 3), dtype=np.uint8)}
    return create_classifier(jax.random.PRNGKey(seed), sample, ["wrist"])


def _predictor(apply_fn):
    import jax

    @jax.jit
    def predict(params, images):
        logits = apply_fn({"params": params}, {"wrist": images[:, None]}, train=False)
        return jax.nn.sigmoid(logits[:, 0])

    return predict


def train_reward(root: Path, expected: str, steps=100, seed=0, batch_size=32):
    if steps < 1 or batch_size < 2 or batch_size % 2:
        raise ValueError("Use positive steps and an even batch size")
    terminal_indices = {}
    backend, train, test = _episodes(root, expected, seed, terminal_indices)
    learner = _init(seed)
    import jax
    import optax
    from flax import serialization
    from serl_launcher.vision.data_augmentations import batched_random_crop

    @jax.jit
    def update(state, images, labels, key):
        crop_key, dropout_key = jax.random.split(key)
        wrist = batched_random_crop(images, crop_key, padding=4)

        def loss(params):
            logits = state.apply_fn({"params": params}, {"wrist": wrist[:, None]},
                                    train=True, rngs={"dropout": dropout_key})
            return optax.sigmoid_binary_cross_entropy(logits[:, 0], labels).mean()

        value, grads = jax.value_and_grad(loss)(state.params)
        return state.apply_gradients(grads=grads), value

    images = np.concatenate([rgb for _, rgb, _ in train])
    labels = np.concatenate([y for _, _, y in train])
    classes = [np.flatnonzero(labels), np.flatnonzero(~labels)]
    rng = np.random.default_rng(seed)
    key = jax.random.PRNGKey(seed)
    for _ in range(steps):
        ix = np.concatenate([rng.choice(group, batch_size // 2) for group in classes])
        key, dropout = jax.random.split(key)
        learner, loss = update(learner, images[ix], labels[ix].astype(np.float32), dropout)
    if not np.isfinite(float(loss)):
        raise ValueError("Non-finite classifier training loss")
    predict = _predictor(learner.apply_fn)
    heldout = np.concatenate([rgb for _, rgb, _ in test])
    scores = np.concatenate([
        np.asarray(predict(learner.params, heldout[i:i + batch_size]))
        for i in range(0, len(heldout), batch_size)
    ])
    metrics = _evaluate(test, scores, terminal_indices)
    report = dict(
        format=FORMAT, contract=expected, backend=backend, threshold=THRESHOLD,
        steps=steps, seed=seed, batch_size=batch_size, loss=float(loss),
        train_episodes=[name for name, _, _ in train],
        heldout_episodes=[name for name, _, _ in test],
        train_positives=len(classes[0]), train_negatives=len(classes[1]),
        metrics=metrics, qualified=_qualifies(metrics),
    )
    blob = serialization.msgpack_serialize(dict(report=report, params=jax.device_get(learner.params)))
    atomic_write(Path(root) / "reward.msgpack", lambda stream: stream.write(blob))
    return report


def load_reward(root, expected, require_qualified=True):
    from flax import serialization

    raw = (Path(root) / "reward.msgpack").read_bytes()
    checkpoint = serialization.msgpack_restore(raw)
    report = checkpoint["report"]
    if (report["format"] != FORMAT or report["contract"] != expected
            or report["threshold"] != THRESHOLD):
        raise ValueError("Wrong reward model, threshold or acquisition contract")
    if (require_qualified or report["backend"] != "sim") and not _qualifies(report["metrics"]):
        raise ValueError("Reward classifier failed the held-out activation criteria")
    predict = _predictor(_init(report["seed"]).apply_fn)
    import jax

    params = jax.device_put(checkpoint["params"])

    def score(rgb):
        if rgb.shape != (1, 128, 128, 3) or rgb.dtype != np.uint8:
            raise ValueError("Expected one uint8 wrist image")
        value = float(predict(params, rgb)[0])
        if not np.isfinite(value):
            raise ValueError("Non-finite reward score")
        return value

    score(np.zeros((1, 128, 128, 3), dtype=np.uint8))  # Warm up before arming.
    score.digest = hashlib.sha256(raw).hexdigest()
    return score
