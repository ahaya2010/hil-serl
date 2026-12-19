"""Gymnasium boundary shared by the hardware operator and simulator."""
import time

import gymnasium as gym
import numpy as np

from .data import Episode, LIVE_SCALE, SCALE
from .safety import goal_region


class ConnectorEnv(gym.Env):
    action_space = gym.spaces.Box(-1, 1, (6,), dtype=np.float32)
    observation_space = gym.spaces.Dict({
        "wrist": gym.spaces.Box(0, 255, (1, 128, 128, 3), dtype=np.uint8),
        "state": gym.spaces.Box(-np.inf, np.inf, (1, 18), dtype=np.float32),
    })

    def __init__(self, arm, meta, *, operator=None, classifier=None, seat=None, horizon=100):
        self.arm, self.meta, self.operator = arm, meta, operator
        self.classifier, self.seat, self.horizon = classifier, seat, horizon
        self.real = meta["backend"] == "real"
        if self.real and (operator is None or seat is None):
            raise ValueError("Live trials require the operator and calibrated socket")
        self.episode = Episode(meta)

    def _observe(self):
        if self.real:
            rgb, stamp, fid = self.operator.image()
            sample = self.arm.read()
            now = time.monotonic_ns()
            if not 0 <= now - stamp <= 70_000_000 or not 0 <= now - sample["time_ns"] <= 50_000_000:
                raise RuntimeError("Stale live frame")
        else:
            sample = self.arm.read()
            rgb, stamp, fid = self.arm.image(), sample["time_ns"], len(self.episode.frames)
        return self.episode.append_frame(sample, rgb, stamp, fid)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.episode = Episode(self.meta)
        if self.real:
            self.operator.open()
            self.arm.open()
        else:
            self.arm.open()
            if not (options or {}).get("continue_from_insert", False):
                self.arm.reset(seed=seed)
            elif self.meta["task"] != "extract" or self.arm.task != "insert" or not self.arm.success():
                raise RuntimeError("A cycle requires a seated insert before extraction")
            else:
                self.arm.task = "extract"
                self.arm.wrench_log = self.arm.wrench_log[-1:]
                self.arm.peak_force = np.linalg.norm(self.arm.read()["wrench"][:3])
        obs = self._observe()
        if self.real:
            pose = self.episode.frames[0]["pose"]
            needed = "extract" if self.meta["task"] == "insert" else "insert"
            if not goal_region(pose, self.seat, needed, starting=True):
                raise RuntimeError("Start outside the calibrated opposite endpoint")
        return obs, {}

    def step(self, action, *, override=None, source="human"):
        e = self.episode
        proposed = np.asarray(action, dtype=np.float32)
        applied = np.asarray(override, dtype=np.float32) if override is not None else proposed
        if not self.action_space.contains(applied) or not self.action_space.contains(proposed):
            raise ValueError("Invalid normalized action")
        start = time.monotonic_ns()
        if self.real and start - e.frames[-1]["force_request_ns"] > 90_000_000:
            raise RuntimeError("Force too old to dispatch")
        self.arm.command(applied * (LIVE_SCALE if self.real else SCALE))
        e.actions.append(applied.copy())
        e.command_ns.append(start)
        e.proposed.append(proposed.copy())
        e.sources.append(source if override is not None else "policy")
        if self.real:
            time.sleep(max(0, (start + 100_000_000 - time.monotonic_ns()) * 1e-9))
        obs = self._observe()
        score = -1.0 if self.classifier is None else float(self.classifier(obs["wrist"]))
        if not np.isfinite(score):
            raise ValueError("Invalid classifier score")
        e.scores.append(score)
        failed = not self.real and self.arm.failed()
        if self.real:
            success = score > 0.85 and goal_region(e.frames[-1]["pose"], self.seat, self.meta["task"])
        else:
            success = self.arm.success() if self.classifier is None else score > 0.85 and not failed
        terminated = bool(success or failed)
        info = {"succeed": bool(success), "failed": failed, "score": score}
        if override is not None and source != "hold":
            info["intervene_action"] = applied
        return obs, float(success), terminated, len(e.actions) >= self.horizon and not terminated, info

    def close(self):
        try:
            self.arm.close()
        finally:
            if self.operator is not None:
                self.operator.close()
