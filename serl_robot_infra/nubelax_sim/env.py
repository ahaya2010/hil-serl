"""P1 FR3 physics environment; P2 task/schema registration is not yet frozen."""

import json
import os
from pathlib import Path
import time

import gymnasium as gym
import numpy as np
from scipy.spatial.transform import Rotation
from nubelax.policy_schema import fixture_transform, transform_point, pack_state, WorkspaceViolation


DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / 'configs' / 'sim_p1.json'


class FR3PhysicsEnv(gym.Env):
    metadata = {'render_modes': ['rgb_array', 'human'], 'render_fps': 20}

    def __init__(self, config_path=None, render_mode='rgb_array', render_backend='egl',
                 render_images=True):
        # Select the backend before the first MuJoCo/OpenGL import in this process.
        import sys
        if 'mujoco' in sys.modules and os.environ.get('MUJOCO_GL') != render_backend:
            raise RuntimeError('Select MUJOCO_GL before importing MuJoCo; use a fresh process')
        if render_backend not in ('egl', 'glfw'):
            raise ValueError('render_backend must be egl or glfw')
        if render_mode == 'human' and render_backend != 'glfw':
            raise ValueError('human rendering requires glfw')
        os.environ['MUJOCO_GL'] = render_backend
        import mujoco
        from .controller import CartesianImpedance
        from .scene import build_scene
        self.mj = mujoco
        self.config = json.loads(Path(config_path or DEFAULT_CONFIG).read_text())
        self.scene_xml = build_scene(self.config)
        self.model = mujoco.MjModel.from_xml_string(self.scene_xml)
        self.data = mujoco.MjData(self.model)
        self.tcp_id = self.model.site('tcp').id
        self.tip_id = self.model.site('peg_tip').id
        self.tool_id = self.model.body('preheld_tool').id
        self.controller = CartesianImpedance(self.model, self.data, self.tcp_id, self.config)
        if render_mode not in ('rgb_array', 'human', None):
            raise ValueError('Unsupported render_mode')
        self.render_mode, self.render_images = render_mode, render_images
        self._renderers, self._viewer = {}, None
        self.viewer_key_callback = None
        self.substep_callback = None
        self.sensor_callback = None
        self._closed, self._needs_reset = False, True
        self.action_space = gym.spaces.Box(-1, 1, (6,), np.float32)
        spaces = {'state': gym.spaces.Box(-np.inf, np.inf, (1, 19), np.float32)}
        if render_images:
            spaces.update({k: gym.spaces.Box(0, 255, (1, 128, 128, 3), np.uint8)
                           for k in self.config['camera_keys']})
        self.observation_space = gym.spaces.Dict(spaces)
        self.reference_trace = np.empty((0, 14))

    def _ik(self, target, rotation):
        from .controller import rotation_error, limit_norm
        m, d, mj = self.model, self.data, self.mj
        d.qpos[:] = [0, -.4, 0, -2.2, 0, 1.8, .785398]
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        for _ in range(500):
            mj.mj_forward(m, d)
            p, r = self.controller.pose()
            error = np.r_[target - p, rotation_error(rotation, r)]
            if np.linalg.norm(error[:3]) < 1e-6 and np.linalg.norm(error[3:]) < 1e-5:
                return
            mj.mj_jacSite(m, d, jp, jr, self.tcp_id)
            jac = np.vstack((jp, jr))
            delta = jac.T @ np.linalg.solve(jac @ jac.T + 1e-5 * np.eye(6), error)
            d.qpos[:] = np.clip(d.qpos + limit_norm(delta, .1),
                               m.jnt_range[:, 0] + .02, m.jnt_range[:, 1] - .02)
        raise RuntimeError('Reset IK did not converge')

    def reset(self, *, seed=None, options=None):
        if self._closed:
            raise RuntimeError('Environment is closed')
        super().reset(seed=seed)
        c, m, d, mj = self.config, self.model, self.data, self.mj
        offset = np.asarray((options or {}).get('tip_offset', [0, 0, 0]), dtype=float)
        if offset.shape != (3,) or not np.isfinite(offset).all() or np.max(np.abs(offset)) > .05:
            raise ValueError('tip_offset must be a finite 3-vector within 5 cm')
        self._needs_reset = True
        mj.mj_resetData(m, d)
        tilt = np.asarray((options or {}).get('orientation_offset', [0, 0, 0]), dtype=float)
        if tilt.shape != (3,) or not np.isfinite(tilt).all() or np.max(np.abs(tilt)) > .1:
            raise ValueError('orientation_offset must be finite xyz angles within 0.1 rad')
        frame = fixture_transform(c)
        rotation = frame[:3, :3] @ Rotation.from_euler('xyz', tilt).as_matrix() @ Rotation.from_euler('x', np.pi).as_matrix()
        tip = transform_point(offset + [0, 0, c['initial_tip_clearance']], frame)
        target = tip - rotation @ np.array([0, 0, c['peg_length']])
        self._ik(target, rotation)
        d.qvel[:] = 0
        mj.mj_forward(m, d)
        self.controller.reset()
        # Only reset uses IK/qpos writes. All subsequent movement is torque-driven.
        for _ in range(1000):
            self.controller.update()
            mj.mj_step(m, d)
            mj.mj_forward(m, d)
            wrench, peak = self.contact_wrench()
            jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv))
            mj.mj_jacSite(m, d, jp, jr, self.tcp_id)
            if d.time >= .2 and np.linalg.norm(jp @ d.qvel) < .001 and peak < .2:
                break
        else:
            raise RuntimeError('Reset failed to settle within 1 second')
        if d.ncon:
            raise RuntimeError(f'Reset contains {d.ncon} contacts; inspect scene')
        self.controller.reset()
        self.steps = 0
        self._needs_reset = False
        self.peak_force = 0.
        self.last_wrench = wrench
        self.reference_trace = np.empty((0, 14))
        return self._observation(), self._info('reset')

    def contact_wrench(self):
        """Sum external contact wrench on the rigid tool, at TCP, in base frame.

        MuJoCo contact force is on geom2; contact.frame stores its axes as rows.
        This is contact ground truth, not a simulated F/T sensor reading.
        """
        wrench, peak = np.zeros(6), 0.
        tcp = self.data.site_xpos[self.tcp_id]
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            b1, b2 = self.model.geom_bodyid[[contact.geom1, contact.geom2]]
            if (b1 == self.tool_id) == (b2 == self.tool_id):
                continue
            local = np.zeros(6)
            self.mj.mj_contactForce(self.model, self.data, i, local)
            sign = 1 if b2 == self.tool_id else -1
            frame = contact.frame.reshape(3, 3)
            force = sign * frame.T @ local[:3]
            torque = sign * frame.T @ local[3:] + np.cross(contact.pos - tcp, force)
            wrench += np.r_[force, torque]
            peak = max(peak, np.linalg.norm(force))
        return wrench, max(peak, np.linalg.norm(wrench[:3]))

    def step(self, action):
        if self._closed or self._needs_reset:
            raise RuntimeError('Call reset before step; closed/finished environments cannot step')
        action = np.asarray(action, dtype=float)
        if action.shape != (6,) or not np.isfinite(action).all():
            raise ValueError('Action must be a finite six-vector')
        try:
            executed = self.controller.accept(action)
        except WorkspaceViolation:
            self._needs_reset = True
            self.steps += 1
            self.reference_trace = np.empty((0, 14))
            self.reference_times = np.empty(0)
            self.force_trace = np.empty((0, 6))
            info = self._info('workspace_or_joint_limit')
            info.update(executed_action=np.zeros(6, np.float32), substeps=0,
                        command_accepted=False)
            return self._observation(), 0., True, False, info
        self.executed_action = executed.copy()
        self.accepted_target = np.r_[self.controller.target_pos,
                                    Rotation.from_matrix(self.controller.target_rot).as_quat()]
        trace, force_trace, trace_times = [], [], []
        reason = 'running'
        for _ in range(self.config['substeps']):
            trace_times.append(float(self.data.time))
            trace.append(self.controller.update())
            self.mj.mj_step(self.model, self.data)
            self.mj.mj_forward(self.model, self.data)
            if not (np.isfinite(self.data.qpos).all() and np.isfinite(self.data.qvel).all()):
                self._needs_reset = True
                raise FloatingPointError('Non-finite physics state')
            if any(w.number for w in self.data.warning):
                self._needs_reset = True
                raise FloatingPointError('MuJoCo reported a numerical/resource warning')
            self.last_wrench, force = self.contact_wrench()
            if self.sensor_callback is not None:
                self.sensor_callback(self._state()[0], int(round(self.data.time * 1e9)))
            force_trace.append(self.last_wrench.copy())
            self.peak_force = max(self.peak_force, force)
            pos = transform_point(self.data.site_xpos[self.tcp_id], fixture_transform(self.config), inverse=True)
            if force > self.config['force_limit']:
                reason = 'force_limit'
                break
            if (np.any(pos < np.array(self.config['workspace_low']) - .001)
                    or np.any(pos > np.array(self.config['workspace_high']) + .001)
                    or np.any(self.data.qpos < self.model.jnt_range[:, 0])
                    or np.any(self.data.qpos > self.model.jnt_range[:, 1])):
                reason = 'workspace_or_joint_limit'
                break
            if self.substep_callback is not None:
                reason = self.substep_callback(force)
                if reason != 'running':
                    break
        self.reference_times = np.asarray(trace_times)
        self.reference_trace = np.asarray(trace)
        self.force_trace = np.asarray(force_trace)
        self.steps += 1
        terminated = reason != 'running'
        truncated = self.steps >= self.config.get("max_episode_steps", 200) and not terminated
        if truncated:
            reason = 'time_limit'
        self._needs_reset = terminated or truncated
        info = self._info(reason)
        info.update(executed_action=executed.astype(np.float32),
                    accepted_target=self.accepted_target.copy(), substeps=len(trace), command_accepted=True)
        # P1 checks physics only; success/reward/stagnation semantics belong to P2.
        return self._observation(), 0., terminated, truncated, info

    def _info(self, reason):
        return {'phase': 'P1', 'task_version': self.config['version'],
                'termination_reason': reason, 'peak_force': self.peak_force,
                'simulation_time': float(self.data.time), 'monotonic_time': time.monotonic(),
                'tip_position': self.data.site_xpos[self.tip_id].copy(),
                'wrench_source': 'tool contacts, base frame, about TCP',
                'wrench': self.last_wrench.copy()}

    def _observation(self):
        obs = {'state': self._state()}
        if self.render_images:
            obs.update({name: self.render_camera(name, 128, 128)[None] for name in self.config['camera_keys']})
        if self.render_mode == 'human':
            self.render()
        return obs

    def _state(self):
        """Measured robot state, also available at the controller sampling rate."""
        jp, jr = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
        self.mj.mj_jacSite(self.model, self.data, jp, jr, self.tcp_id)
        pos, rot = self.controller.pose()
        return pack_state(pos, rot, np.r_[jp @ self.data.qvel, jr @ self.data.qvel],
                          self.last_wrench, self.config['gripper_width'])

    def render_camera(self, camera='wrist_2', width=640, height=480):
        if self._closed:
            raise RuntimeError('Environment is closed')
        key = (width, height)
        if key not in self._renderers:
            self._renderers[key] = self.mj.Renderer(self.model, height=height, width=width)
        renderer = self._renderers[key]
        renderer.update_scene(self.data, camera=camera)
        return renderer.render().copy()

    def render(self):
        if self._closed:
            raise RuntimeError('Environment is closed')
        if self.render_mode == 'human':
            if self._viewer is None:
                import mujoco.viewer
                self._viewer = mujoco.viewer.launch_passive(
                    self.model, self.data, key_callback=self.viewer_key_callback)
                self._viewer.cam.lookat[:] = [.35, 0, .3]
                self._viewer.cam.distance = 1.4
                self._viewer.cam.azimuth = 135
                self._viewer.cam.elevation = -25
            self._viewer.sync()
            return None
        return self.render_camera()

    def close(self):
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
        for renderer in self._renderers.values():
            renderer.close()
        self._renderers.clear()
        self._closed = True
