"""Policy-side wrappers for the NubelaX simulation and mock environments."""

from __future__ import annotations

import json
from pathlib import Path

import gymnasium as gym
import numpy as np


def guard_nonpositive_z(action: np.ndarray) -> tuple[np.ndarray, bool]:
    """Clamp positive vertical deltas without changing the other axes."""
    value = np.asarray(action, dtype=np.float32)
    if value.shape != (6,) or not np.isfinite(value).all():
        raise ValueError("NubelaX actions must contain six finite values")
    guarded = value.copy()
    changed = bool(guarded[2] > 0.0)
    if changed:
        guarded[2] = 0.0
    return guarded, changed


class NubelaXStateNormalizer(gym.ObservationWrapper):
    """Apply training-set state statistics at the policy observation boundary."""

    def __init__(self, env, stats_path):
        super().__init__(env)
        path = Path(stats_path)
        data = json.loads(path.read_text())
        self._mean = np.asarray(data["mean"], dtype=np.float32)
        self._std = np.asarray(data["std"], dtype=np.float32)
        if self._mean.shape != (19,) or self._std.shape != (19,):
            raise ValueError("NubelaX state stats must contain 19-dimensional mean/std")
        self._std = np.where(self._std < 1e-8, 1.0, self._std)

    def observation(self, observation):
        normalized = dict(observation)
        state = np.asarray(observation["state"], dtype=np.float32)
        if state.shape[-1] != 19:
            raise ValueError("NubelaX state observations must have 19 features")
        normalized["state"] = ((state - self._mean) / self._std).astype(np.float32)
        return normalized


class NubelaXZGuardWrapper(gym.ActionWrapper):
    """Apply the Z guard after policy inference and before the env queue."""

    def step(self, action):
        raw = np.asarray(action, dtype=np.float32)
        guarded, changed = guard_nonpositive_z(raw)
        observation, reward, terminated, truncated, info = self.env.step(guarded)
        info = dict(info)
        info["policy_action"] = raw.copy()
        info["guarded_action"] = guarded.copy()
        info["z_guard_applied"] = changed
        return observation, reward, terminated, truncated, info
