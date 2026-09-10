"""MuJoCo contact environment for headless peg-in-hole software validation."""

from collections import deque
from pathlib import Path
import time
import uuid
import xml.etree.ElementTree as ET

import gymnasium as gym
import numpy as np
from scipy.spatial.transform import Rotation

from nubelax.env import NubelaXRobotEnv


class NubelaXSimEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}
    scale = np.array([0.002] * 3 + [0.02] * 3)
    tip_offset = np.array([0., 0., -0.025])
    lower = np.array([-0.045, -0.045, 0.008])
    upper = np.array([0.045, 0.045, 0.11])
    socket_top = 0.05
    success_depth = 0.032

    def __init__(self, spec_only=False, max_episode_steps=160, force_limit=100.0):
        spec = NubelaXRobotEnv(spec_only=True)
        self.observation_space, self.action_space = spec.observation_space, spec.action_space
        spec.close()
        self.spec_only = spec_only
        self.max_episode_steps = max_episode_steps
        self.force_limit = force_limit
        self.renderer = None
        self._needs_reset = True
        self.closed = False
        if spec_only:
            return
        import mujoco
        self.mj = mujoco
        root = ET.parse(Path(__file__).parent / "assets/peg_in_hole.xml").getroot()
        for camera in root.findall("worldbody/camera"):
            zaxis = np.fromstring(camera.get("pos"), sep=" ") - np.array([0., 0., 0.07])
            zaxis /= np.linalg.norm(zaxis)
            xaxis = np.cross([0., 0., 1.], zaxis)
            xaxis /= np.linalg.norm(xaxis)
            camera.set("xyaxes", " ".join(map(str, np.r_[xaxis, np.cross(zaxis, xaxis)])))
            camera.set("fovy", "50")
        socket = root.find("worldbody/body[@name='socket']")
        for index in range(16):
            angle = index * 2 * np.pi / 16
            ET.SubElement(socket, "geom", name=f"wall_{index}", type="box",
                          size="0.02 0.012 0.025", pos=f"{0.029*np.cos(angle)} {0.029*np.sin(angle)} 0.025",
                          euler=f"0 0 {angle}", rgba="0.48 0.61 0.70 1")
        self.model_xml = ET.tostring(root, encoding="unicode")
        self.model = mujoco.MjModel.from_xml_string(self.model_xml)
        self.data = mujoco.MjData(self.model)
        self.peg_id = self.model.geom("peg_collision").id
        self.tcp_id = self.model.site("tcp").id
        self.wall_ids = [self.model.geom(f"wall_{index}").id for index in range(16)]

    def _require_live(self):
        if self.spec_only or self.closed:
            raise RuntimeError("Environment is schema-only or closed")

    def _rotation(self):
        return Rotation.from_quat(self.data.qpos[3:7][[1, 2, 3, 0]])

    def _wrench(self):
        force, torque = np.zeros(3), np.zeros(3)
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            if self.peg_id not in (contact.geom1, contact.geom2):
                continue
            local = np.zeros(6)
            self.mj.mj_contactForce(self.model, self.data, index, local)
            sign = 1.0 if contact.geom2 == self.peg_id else -1.0
            world = sign * contact.frame.reshape(3, 3).T @ local[:3]
            force += world
            torque += sign * contact.frame.reshape(3, 3).T @ local[3:]
            torque += np.cross(contact.pos - self.data.site_xpos[self.tcp_id], world)
        return force, torque

    def _observation(self):
        force, torque = self._wrench()
        velocity = np.zeros(6)
        self.mj.mj_objectVelocity(self.model, self.data, self.mj.mjtObj.mjOBJ_SITE,
                                 self.tcp_id, velocity, 0)
        state = np.r_[self.data.site_xpos[self.tcp_id], self._rotation().as_euler("xyz"),
                      velocity[3:], velocity[:3], force, torque, 0.0].astype(np.float32)
        obs = {"state": state[None]}
        for key in ("wrist_1", "wrist_2"):
            obs[key] = self.render(key)[..., ::-1].copy()[None]  # Match the mock's BGR contract.
        if not self.observation_space.contains(obs) or not np.isfinite(state).all():
            raise RuntimeError("Nonfinite or invalid simulation observation")
        return obs

    def render(self, camera="wrist_1"):
        self._require_live()
        if self.renderer is None:
            self.renderer = self.mj.Renderer(self.model, height=128, width=128)
        self.renderer.update_scene(self.data, camera=camera)
        return self.renderer.render().copy()

    def reset(self, *, seed=None, options=None):
        self._require_live()
        super().reset(seed=seed)
        self.mj.mj_resetData(self.model, self.data)
        options = options or {}
        self.randomization = dict(clearance_m=float(self.np_random.uniform(0.0008, 0.0016)),
                                  friction=float(self.np_random.uniform(0.3, 0.8)),
                                  delay_steps=int(self.np_random.integers(0, 3)))
        self.randomization.update(options.get("randomization", {}))
        if not (0.0003 <= self.randomization["clearance_m"] <= 0.004
                and 0.1 <= self.randomization["friction"] <= 1.5
                and self.randomization["delay_steps"] in (0, 1, 2)):
            raise ValueError("Randomization outside validated bounds")
        radius = 0.008 + self.randomization["clearance_m"] + 0.02
        for index, geom in enumerate(self.wall_ids):
            angle = index * 2 * np.pi / 16
            self.model.geom_pos[geom, :2] = radius * np.array([np.cos(angle), np.sin(angle)])
        self.model.geom_friction[:, 0] = self.randomization["friction"]
        xyz = np.r_[self.np_random.uniform(-0.014, 0.014, 2), 0.085]
        euler = np.r_[self.np_random.uniform(-0.06, 0.06, 2), self.np_random.uniform(-0.15, 0.15)]
        rotation = Rotation.from_euler("xyz", euler)
        quat = rotation.as_quat()[[3, 0, 1, 2]]
        body_xyz = xyz - rotation.apply(self.tip_offset)
        self.data.qpos[:] = np.r_[body_xyz, quat]
        self.data.mocap_pos[0], self.data.mocap_quat[0] = body_xyz, quat
        self.mj.mj_forward(self.model, self.data)
        self._queue = deque([np.zeros(6) for _ in range(self.randomization["delay_steps"])])
        self._steps, self._needs_reset = 0, False
        self.episode_id = uuid.uuid4().hex
        self.peak_force = 0.0
        return self._observation(), dict(episode_id=self.episode_id, seed=seed,
                                         randomization=self.randomization.copy(), succeed=False)

    def step(self, action):
        self._require_live()
        if self._needs_reset:
            raise RuntimeError("Reset is required before stepping")
        proposed = np.asarray(action, dtype=np.float32)
        if proposed.shape != (6,) or not np.isfinite(proposed).all():
            raise ValueError("Action must have six finite values")
        self._queue.append(np.clip(proposed, -1, 1))
        selected = self._queue.popleft()
        xyz = self.data.site_xpos[self.tcp_id].copy()
        new_xyz = np.clip(xyz + selected[:3] * self.scale[:3], self.lower, self.upper)
        current = self._rotation()
        rotation = Rotation.from_rotvec(selected[3:] * self.scale[3:]) * current
        if np.any(np.abs(rotation.as_rotvec()) > 0.25):
            rotation = current
        executed = np.r_[(new_xyz - xyz) / self.scale[:3],
                          (rotation * current.inv()).as_rotvec() / self.scale[3:]]
        self.data.mocap_pos[0] = new_xyz - rotation.apply(self.tip_offset)
        self.data.mocap_quat[0] = rotation.as_quat()[[3, 0, 1, 2]]
        substep_peak = 0.0
        for _ in range(25):
            self.mj.mj_step(self.model, self.data)
            substep_peak = max(substep_peak, np.linalg.norm(self._wrench()[0]))
            if substep_peak > self.force_limit:
                break
        self.peak_force = max(self.peak_force, substep_peak)
        self._steps += 1
        obs = self._observation()
        pose = obs["state"][0, :6]
        depth = float(self.socket_top - pose[2])
        limit = bool(np.any(pose[:3] < self.lower - 0.002) or np.any(pose[:3] > self.upper + 0.002))
        fault = substep_peak > self.force_limit or limit
        success = (depth >= self.success_depth and np.linalg.norm(pose[:2]) < self.randomization["clearance_m"]
                   and np.linalg.norm(pose[3:5]) < 0.04 and not fault)
        terminated = bool(success or fault)
        truncated = self._steps >= self.max_episode_steps and not terminated
        reason = ("force_limit" if substep_peak > self.force_limit else "workspace_limit" if limit
                  else "success" if success else "time_limit" if truncated else "running")
        self._needs_reset = terminated or truncated
        return obs, float(success), terminated, truncated, dict(
            succeed=bool(success), episode_id=self.episode_id, executed_action=executed.astype(np.float32),
            termination_reason=reason, insertion_depth_m=depth, peak_force_n=float(self.peak_force),
            sim_time_s=float(self.data.time), observation_timestamp_ns=time.time_ns(),
            randomization=self.randomization.copy())

    def pause(self):
        self._needs_reset = True

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
        self.closed = True
        self._needs_reset = True


def scripted_action(obs):
    """Privileged state controller for synthetic demonstrations, not learned behavior."""
    state = obs["state"][0]
    error = -state[:2]
    rotation = Rotation.from_euler("xyz", state[3:6]).inv().as_rotvec()
    ready = np.linalg.norm(error) < 0.00035 and np.linalg.norm(rotation) < 0.008
    return np.clip(np.r_[0.35 * error / 0.002, -0.8 if ready else 0.0,
                          0.35 * rotation / 0.02], -1, 1).astype(np.float32)
