"""Gymnasium adapter for the versioned NubelaX development protocol."""

import base64
import json
from pathlib import Path
import time
import uuid

import cv2
import gymnasium as gym
import numpy as np
import requests
from scipy.spatial.transform import Rotation


class RobotTransportError(RuntimeError):
    pass


class NubelaXRobotEnv(gym.Env):
    """Schema-only construction has no network, camera or input-device effects."""

    metadata = {"render_modes": []}
    state_fields = {"tcp_pose": (0, 6), "tcp_vel": (6, 12), "tcp_force": (12, 15),
                    "tcp_torque": (15, 18), "gripper_pose": (18, 19)}

    def __init__(self, server_url="http://127.0.0.1:5100", spec_only=False,
                 max_episode_steps=40, timeout_s=0.5, hz=20, log_dir=None):
        if max_episode_steps < 1 or timeout_s <= 0 or hz < 0:
            raise ValueError("Invalid episode, timeout or rate limit")
        self.server_url = server_url.rstrip("/")
        self.spec_only = spec_only
        self.max_episode_steps = max_episode_steps
        self.timeout_s = timeout_s
        self.hz = hz
        self.action_space = gym.spaces.Box(-1, 1, (6,), dtype=np.float32)
        self.observation_space = gym.spaces.Dict({
            "state": gym.spaces.Box(-np.inf, np.inf, (1, 19), dtype=np.float32),
            **{key: gym.spaces.Box(0, 255, (1, 128, 128, 3), dtype=np.uint8)
               for key in ("wrist_1", "wrist_2")},
        })
        self.log_dir = Path(log_dir) if log_dir else None
        self.mode = "disconnected"
        self._http = requests.Session()
        self._http.trust_env = False  # Local mock traffic must not traverse SSH host proxies.
        self._needs_reset = True
        self._log = None
        self._intervention = None
        self.episode_id = None
        self.policy_version = 0

    def _record(self, event, **fields):
        if self._log:
            self._log.write(json.dumps(dict(event=event, episode_id=self.episode_id,
                                            timestamp_ns=time.time_ns(), **fields)) + "\n")
            self._log.flush()

    def _request(self, route, data):
        if self.spec_only:
            raise RuntimeError("spec_only environments expose spaces; reset/step are disabled")
        try:
            response = self._http.post(self.server_url + route, json=data, timeout=self.timeout_s)
            response.raise_for_status()
            result = response.json()
            if (not isinstance(result, dict) or result.get("protocol") != "nubelax-mock-v1"
                    or result.get("backend") != "mock"):
                raise ValueError("This adapter currently supports only the mock protocol")
            if (result.get("mode") not in {"ready", "running", "paused", "estop", "fault"}
                    or not isinstance(result.get("session"), str)
                    or not isinstance(result.get("seq"), int)
                    or not isinstance(result.get("timestamp_ns"), int)):
                raise ValueError("Invalid response metadata")
            if route == "/step":
                executed = np.asarray(result.get("executed_action"), dtype=float)
                if (executed.shape != (7,) or not np.isfinite(executed).all()
                        or np.any(np.abs(executed) > 1.00001)
                        or not isinstance(result.get("terminated"), bool)
                        or result.get("reward") not in (0.0, 1.0)
                        or not isinstance(result.get("reason"), str)):
                    raise ValueError("Invalid step response")
            return result
        except (requests.RequestException, ValueError, TypeError) as error:
            self._transport_fault(route, error)

    def _transport_fault(self, route, error):
        self.mode = "disconnected" if isinstance(error, requests.ConnectionError) else "fault"
        self._needs_reset = True
        self._record("transport_fault", route=route, mode=self.mode, error=str(error))
        # Do not retry a possibly executed motion command.
        try:
            self._http.post(self.server_url + "/pause", json={}, timeout=self.timeout_s)
        except requests.RequestException:
            pass
        raise RobotTransportError(f"{route}: {error}") from error

    def _observation(self, response):
        try:
            return self._decode_observation(response)
        except (KeyError, ValueError, TypeError, IndexError, cv2.error, RobotTransportError) as error:
            self._transport_fault("observation", error)

    def _decode_observation(self, response):
        pose = np.asarray(response["pose"], dtype=np.float64)
        state = np.r_[pose[:3], Rotation.from_quat(pose[3:]).as_euler("xyz"),
                      response["velocity"], response["force"], response["torque"], response["gripper"]]
        obs = {"state": state.astype(np.float32)[None]}
        for key in ("wrist_1", "wrist_2"):
            raw = np.frombuffer(base64.b64decode(response["images"][key], validate=True), dtype=np.uint8)
            image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            if image is None or image.shape != (128, 128, 3):
                raise RobotTransportError("Invalid camera image")
            obs[key] = image[None]
        if not self.observation_space.contains(obs) or not np.isfinite(state).all():
            raise RobotTransportError("Invalid observation shape or numeric state")
        return obs

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        reset_seed = int(self.np_random.integers(0, 2**31))
        response = self._request("/reset", {"seed": reset_seed})
        obs = self._observation(response)
        self._finish_log("reset")
        self.episode_id = uuid.uuid4().hex
        self._steps = 0
        self._session = response["session"]
        self._seq = response["seq"]
        self.mode = response["mode"]
        self._needs_reset = False
        self._intervention = None
        if self.log_dir:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            self._log = (self.log_dir / f"{self.episode_id}.jsonl").open("x")
        self._record("reset", schema="nubelax-mock-v1", backend="mock", seed=reset_seed,
                     action_frame="base", rotation="rotvec", image_encoding="BGR uint8 PNG",
                     action_scale=[0.002] * 3 + [0.02] * 3,
                     max_episode_steps=self.max_episode_steps, state_fields=self.state_fields,
                     calibration_id="mock-none")
        return obs, {"succeed": False, "episode_id": self.episode_id}

    def set_intervention(self, action):
        """Inject one synthetic correction, independent of any keyboard backend."""
        value = np.asarray(action, dtype=np.float32)
        if value.shape != (6,) or not np.isfinite(value).all():
            raise ValueError("Intervention must have six finite values")
        self._intervention = value.copy()

    def step(self, action):
        if self._needs_reset:
            raise RuntimeError("Reset is required before the next motion command")
        proposed = np.asarray(action, dtype=np.float32)
        if proposed.shape != (6,) or not np.isfinite(proposed).all():
            raise ValueError("Action must have six finite values")
        started = time.monotonic()
        intervention = self._intervention is not None
        selected = self._intervention if intervention else proposed
        self._intervention = None
        selected = np.clip(selected, -1, 1)
        response = self._request("/step", dict(
            action=np.r_[selected, 0.0].tolist(), session=self._session, seq=self._seq + 1,
            deadline_ns=time.time_ns() + int(self.timeout_s * 1e9)))
        obs = self._observation(response)
        self._seq = response["seq"]
        self._steps += 1
        terminated = bool(response["terminated"])
        truncated = self._steps >= self.max_episode_steps and not terminated
        executed = np.asarray(response["executed_action"][:6], dtype=np.float32)
        info = dict(succeed=bool(response["reward"]), episode_id=self.episode_id,
                    executed_action=executed, termination_reason=response["reason"],
                    observation_timestamp_ns=response["timestamp_ns"])
        if intervention:
            info["intervene_action"] = executed.copy()
        self.mode = response["mode"]
        if terminated or truncated:
            self._needs_reset = True
            if truncated:
                info["termination_reason"] = "time_limit"
                self.pause()
        self._record("step", seq=self._seq, proposed_action=proposed.tolist(),
                     policy_version=self.policy_version,
                     executed_action=executed.tolist(), intervention=intervention,
                     reward=response["reward"], terminated=terminated, truncated=truncated,
                     reason=info["termination_reason"], state=obs["state"][0].tolist(),
                     observation_timestamp_ns=response["timestamp_ns"])
        if self.hz:
            time.sleep(max(0, 1 / self.hz - (time.monotonic() - started)))
        return obs, float(response["reward"]), terminated, truncated, info

    def pause(self):
        self._needs_reset = True
        response = self._request("/pause", {})
        self.mode = response["mode"]

    def _finish_log(self, reason):
        if self._log:
            self._record("end", reason=reason)
            self._log.close()
            self._log = None

    def close(self):
        if not self.spec_only and self.episode_id is not None:
            try:
                self.pause()
            except RobotTransportError:
                pass
        self._finish_log("close")
        self._http.close()
