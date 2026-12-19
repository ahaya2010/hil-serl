"""Official HIL-SERL agents with validated episode-level disk transport."""
from collections import deque
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import time

from flax import serialization
from flax.core import freeze
import jax
import numpy as np

from serl_launcher.utils.launcher import make_bc_agent, make_sac_pixel_agent

from .data import atomic_write, load


@lru_cache(maxsize=2)
def make_agent(method, seed):
    sample = {"wrist": np.zeros((1, 128, 128, 3), np.uint8),
              "state": np.zeros((1, 18), np.float32)}
    factory = make_bc_agent if method == "bc" else make_sac_pixel_agent
    return factory(seed, sample, np.zeros(6, np.float32), image_keys=("wrist",))


class Replay:
    """Demos and corrections in prior. All online experience in online."""
    def __init__(self, root, expected, capacity=200_000, corrections=True):
        self.root, self.expected = Path(root), expected
        self.prior, self.online = deque(maxlen=capacity), deque(maxlen=capacity)
        self.seen = set()
        self.corrections = corrections
        self.demonstrations = self.online_steps = 0
        self.identities = set()

    def refresh(self, online=True):
        for kind in (["demo", "online"] if online else ["demo"]):
            for path in sorted((self.root / kind).glob("*.npz")):
                if path in self.seen:
                    continue
                meta, d = load(path, self.expected)
                if meta["kind"] != kind:
                    raise ValueError(f"Incorrect pool: {path}")
                identity = int(d["time_ns"][0])
                if identity in self.identities:
                    raise ValueError(f"Duplicate episode in replay: {path}")
                self.identities.add(identity)
                self.seen.add(path)
                if kind == "demo" and meta["outcome"] != "success":
                    continue
                # Drop full-rate telemetry only after the integrity check. Raw
                # data stays on disk, while references share T+1 frames in RAM.
                part = {k: d[k] for k in ("state", "rgb", "actions")}
                active = np.flatnonzero(d["source"] != "hold")
                if kind == "demo" and len(active):
                    self.demonstrations += 1
                for i in active:
                    source = d["source"][i]
                    last = i == active[-1]
                    item = (part, i, float(last and meta["outcome"] == "success"),
                            float(not last or meta["outcome"] == "timeout"))
                    if kind == "online":
                        self.online.append(item)
                        self.online_steps += 1
                    if source in ("expert", "human") and (kind == "demo" or self.corrections):
                        self.prior.append(item)

    def sample(self, rng, batch_size, method, use_force=True):
        if batch_size <= 0 or batch_size % 2:
            raise ValueError("Expected a positive even batch size")
        def draw(pool, count):
            return [pool[i] for i in rng.integers(len(pool), size=count)]
        if method == "bc":
            rows = draw(self.prior, batch_size)
        else:
            rows = draw(self.prior, batch_size // 2) + draw(self.online, batch_size // 2)

        def obs(offset):
            states = np.stack([d["state"][i + offset] for d, i, _, _ in rows])
            rgb = np.stack([d["rgb"][i + offset] for d, i, _, _ in rows])
            if not use_force:
                states[:, -6:] = 0
            return dict(state=states[:, None], wrist=rgb[:, None])
        return freeze(dict(observations=obs(0), next_observations=obs(1),
                           actions=np.stack([d["actions"][i] for d, i, _, _ in rows]),
                           rewards=np.array([r for _, _, r, _ in rows], np.float32),
                           masks=np.array([m for _, _, _, m in rows], np.float32)))


def write_model(path, payload, metadata):
    # Single atomic file. No pickle, no executable checkpoint content.
    header = json.dumps(metadata, sort_keys=True).encode() + b"\n"
    def emit(f):
        f.write(header)
        f.write(serialization.to_bytes(payload))
    atomic_write(path, emit)


def read_model(path, expected, role):
    with Path(path).open("rb") as f:
        metadata = json.loads(f.readline())
        if metadata["contract"] != expected or metadata["role"] != role:
            raise ValueError("Wrong policy task, calibration, domain or checkpoint type")
        return metadata, f.read()


class Policy:
    """Refresh only between episodes, never during RT control."""
    def __init__(self, path, expected, *, real=False):
        self.path, self.expected, self.real = Path(path), expected, real
        self.agent = None
        self.refresh()

    def refresh(self):
        meta, raw = read_model(self.path, self.expected, "actor")
        if self.real and not meta["use_force"]:
            raise ValueError("Force ablation is not a deployment model")
        if self.agent is None:
            self.agent = make_agent(meta["method"], meta["seed"])
        elif meta["method"] != self.meta["method"] or meta["use_force"] != self.meta["use_force"]:
            raise ValueError("Cannot switch agent architecture during a run")
        if self.agent is not None and hasattr(self, "meta") and meta["step"] < self.meta["step"]:
            raise ValueError("Refusing to roll back the running actor")
        self.meta = meta
        self.digest = hashlib.sha256(raw).hexdigest()
        params = serialization.from_bytes(self.agent.state.params, raw)
        self.agent = self.agent.replace(state=self.agent.state.replace(params=jax.device_put(params)))
        obs = {"wrist": np.zeros((1, 128, 128, 3), np.uint8), "state": np.zeros((1, 18), np.float32)}
        for deterministic in (True, False):
            self(obs, np.random.default_rng(0), deterministic)

    def __call__(self, obs, rng, deterministic):
        if not self.meta["use_force"]:
            obs = dict(obs, state=obs["state"].copy())
            obs["state"][..., -6:] = 0
        key = jax.random.PRNGKey(int(rng.integers(2**31)))
        a = np.asarray(self.agent.sample_actions(obs, seed=key, argmax=deterministic))
        if not np.isfinite(a).all():
            raise ValueError("Policy produced a nonfinite action")
        return a.clip(-1, 1)


def learn(root, expected, output, *, method="sac", seed=0, steps=1000, batch=256,
          period=50, use_force=True, resume=False, wait=False, corrections=True,
          min_online=100, on_publish=None, updates_per_transition=None):
    root, output = Path(root), Path(output)
    replay = Replay(root, expected, corrections=corrections)
    replay.refresh(online=method == "sac")
    if not replay.demonstrations or not replay.prior:
        raise ValueError("Collect successful demonstrations first")
    if updates_per_transition is not None and (
            not wait or method != "sac" or not np.isfinite(updates_per_transition) or updates_per_transition <= 0):
        raise ValueError("Use positive pacing with SAC and --wait")
    model = output / "actor.msgpack"
    checkpoint = output / "learner.msgpack"
    if not resume and (model.exists() or checkpoint.exists()):
        raise FileExistsError("Choose a new output or pass --resume")
    agent = make_agent(method, seed)
    rng = np.random.default_rng(seed)
    meta = dict(method=method, contract=expected, seed=seed, use_force=use_force,
                corrections=corrections, batch=batch)
    start = 0
    if resume:
        saved, raw = read_model(checkpoint, expected, "learner")
        if not all(saved[k] == v for k, v in meta.items()):
            raise ValueError("Resume configuration mismatch")
        agent = agent.replace(state=jax.device_put(serialization.from_bytes(agent.state, raw)))
        rng.bit_generator.state = saved["rng"]
        start = saved["step"]
    if steps <= start or period < 1:
        raise ValueError("Steps must exceed the saved update count and publish period must be positive")

    def publish(step, agent):
        write_model(model, agent.state.params, dict(meta, step=step, role="actor"))
        if on_publish:
            on_publish(model, step)

    def save(step, agent):
        write_model(checkpoint, jax.device_get(agent.state), dict(
            meta, step=step, role="learner", rng=rng.bit_generator.state))

    if not resume:
        save(0, agent)
    publish(start, agent)
    replay.refresh(online=method == "sac")
    while method == "sac" and len(replay.online) < min_online:
        if not wait:
            raise ValueError("Waiting for online data. Start actor then --resume, or use --wait")
        time.sleep(1)
        replay.refresh()

    for step in range(start + 1, steps + 1):
        if updates_per_transition is not None:
            while step > int(replay.online_steps * updates_per_transition):
                time.sleep(1)
                replay.refresh()
        if method == "sac":
            agent, _ = agent.update(replay.sample(rng, batch, method, use_force),
                                    networks_to_update=frozenset({"critic"}))
        agent, info = agent.update(replay.sample(rng, batch, method, use_force))
        if step % period == 0 or step == steps:
            metrics = {jax.tree_util.keystr(k): float(v)
                       for k, v in jax.tree_util.tree_leaves_with_path(info)}
            if not np.isfinite(list(metrics.values())).all():
                raise ValueError("Non-finite learner update")
            result = dict(step=step, prior=len(replay.prior), online=len(replay.online), **metrics)
            save(step, agent)
            with (output / "progress.jsonl").open("a") as f:
                f.write(json.dumps(result) + "\n")
            print(json.dumps(result), flush=True)
            publish(step, agent)
            replay.refresh(online=method == "sac")
    return result
