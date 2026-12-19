"""Versioned MuJoCo insertion task implementing fr3-preheld-v1."""

import hashlib
import json
from pathlib import Path
import uuid

import gymnasium as gym
import numpy as np

from nubelax.policy_schema import (SCHEMA_ID, ACTION_SCALE, spaces, select_action,
                                   fixture_transform, transition_flags)
from .task import InsertionTask, insertion_geometry

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / 'configs/sim_p2_l1.json'


class NubelaXSimEnv(gym.Env):
    metadata = {'render_modes': ['rgb_array', 'human'], 'render_fps': 20}

    def __init__(self, config_path=None, spec_only=False, render_backend='egl', render_mode='rgb_array'):
        self.schema_id = SCHEMA_ID
        self.action_space, self.observation_space = spaces()
        self.spec_only = spec_only
        self.render_mode = render_mode
        self.physics = None
        self._closed, self._needs_reset = False, True
        self._intervention = None
        if spec_only:
            return
        path = Path(config_path or DEFAULT_CONFIG)
        self.config = json.loads(path.read_text())
        self.config_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        if (self.config['schema'] != SCHEMA_ID or
                not np.array_equal(self.config['action_scale'], ACTION_SCALE) or
                not np.isclose(self.config['timestep'] * self.config['substeps'], .05)):
            raise ValueError('Task does not implement the frozen policy contract')
        from .env import FR3PhysicsEnv
        self.physics = FR3PhysicsEnv(path, render_mode=render_mode, render_backend=render_backend)
        self.physics.substep_callback = self._substep
        self.render_mode = render_mode

    def _available(self):
        if self.spec_only or self._closed:
            raise RuntimeError('spec_only or closed environment cannot reset/step/render')

    def reset(self, *, seed=None, options=None):
        self._available()
        super().reset(seed=seed)
        self._needs_reset = True
        self._intervention = None
        self.episode_seed = int(seed) if seed is not None else int(self.np_random.integers(2**31))
        rng = np.random.default_rng(self.episode_seed)
        c = self.config['task']
        sampled = {'tip_offset': [*rng.uniform(-c['reset_xy_m'], c['reset_xy_m'], 2), 0.],
                   'orientation_offset': [*rng.uniform(-c['reset_tilt_rad'], c['reset_tilt_rad'], 2), 0.]}
        if options:
            unknown = set(options) - set(sampled)
            if unknown:
                raise ValueError(f'Unknown reset options: {unknown}')
            sampled.update(options)
        self.randomization = {key: np.asarray(value, dtype=float).tolist() for key, value in sampled.items()}
        self.episode_id = uuid.uuid4().hex
        self.task = InsertionTask(self.config)
        obs, info = self.physics.reset(seed=self.episode_seed, options=sampled)
        self._needs_reset = False
        return obs, self._info(info, False, False, 'none', None)

    def geometry(self):
        pos, rot = self.physics.controller.pose()
        return insertion_geometry(pos, rot, self.config)

    def _substep(self, force):
        p = self.physics
        penetration = min((p.data.contact[i].dist for i in range(p.data.ncon)
                           if p.tool_id in p.model.geom_bodyid[[p.data.contact[i].geom1, p.data.contact[i].geom2]]), default=0.)
        direction = -fixture_transform(self.config)[:3, 2]
        speed = np.dot(p.executed_action[:3] * ACTION_SCALE[:3] / .05, direction)
        return self.task.update(float(p.data.time), self.geometry(), force, speed, penetration)

    def set_intervention(self, action, source='scripted'):
        self._available()
        if self._needs_reset:
            raise RuntimeError('Reset before setting an intervention')
        selected = select_action(np.zeros(6), action, source)
        self._intervention = selected, source

    def step(self, action):
        self._available()
        if self._needs_reset:
            raise RuntimeError('Reset is required')
        correction, source = self._intervention if self._intervention is not None else (None, 'none')
        selected = select_action(action, correction, source)
        self._intervention = None
        command_time = int(round(self.physics.data.time * 1e9))
        try:
            obs, _, terminated, truncated, info = self.physics.step(selected)
        except Exception:
            self._needs_reset = True
            raise
        self._needs_reset = terminated or truncated
        info = self._info(info, terminated, truncated, source, command_time)
        if correction is not None:
            info['intervene_action'] = info['executed_action'].copy()
        return obs, float(info['succeed']), terminated, truncated, info

    def camera_calibration(self):
        """Effective 128px intrinsics and current base-to-optical camera poses."""
        result = {}
        for key in ('wrist_1', 'wrist_2'):
            p = self.physics
            index = p.model.camera(key).id
            f = 64 / np.tan(np.deg2rad(p.model.cam_fovy[index]) / 2)
            t = np.eye(4)
            t[:3, :3] = p.data.cam_xmat[index].reshape(3, 3) @ np.diag([1, -1, -1])
            t[:3, 3] = p.data.cam_xpos[index]
            result[key] = {'K': [[f, 0, 64], [0, f, 64], [0, 0, 1]],
                           'base_T_optical': t.tolist(), 'resolution': [128, 128],
                           'axes': 'x right, y down, z forward', 'distortion': [0.] * 5,
                           'pixel_convention': 'pixel centres at half-integer coordinates',
                           'timestamp_ns': int(round(p.data.time * 1e9))}
        return result

    def contact_details(self):
        p, records = self.physics, []
        for i in range(p.data.ncon):
            contact = p.data.contact[i]
            if p.tool_id not in p.model.geom_bodyid[[contact.geom1, contact.geom2]]:
                continue
            local = np.zeros(6)
            p.mj.mj_contactForce(p.model, p.data, i, local)
            records.append({'geom1': p.model.geom(contact.geom1).name,
                            'geom2': p.model.geom(contact.geom2).name,
                            'position_base': contact.pos.copy().tolist(),
                            'contact_axes_rows': contact.frame.reshape(3,3).copy().tolist(),
                            'wrench_on_geom2_contact_frame': local.tolist(),
                            'distance_m': float(contact.dist)})
        return records

    def _info(self, info, terminated, truncated, source, command_time):
        timestamp = int(round(self.physics.data.time * 1e9))
        info.update(phase='P2', schema=SCHEMA_ID, backend='mujoco',
                    task_version=self.config['version'], config_sha256=self.config_sha256,
                    calibration_id=self.config['calibration_id'], episode_id=self.episode_id,
                    seed=self.episode_seed, randomization=self.randomization.copy(),
                    succeed=info['termination_reason'] == 'success',
                    success_source='MuJoCo geometric oracle with continuous simulation-time hold',
                    geometry=self.geometry(), success_hold_s=self.task.hold_elapsed,
                    observation_timestamp_ns=timestamp, observation_clock='simulation',
                    camera_timestamp_ns={k: timestamp for k in ('wrist_1', 'wrist_2')},
                    action_timestamp_ns=command_time, intervention_source=source,
                    gripper_source='configured', raw_contacts=self.contact_details(),
                    wrench_bias=[0.] * 6, wrench_filter='none',
                    wrench_load_compensation='contact ground truth excludes gravity/inertia',
                    **transition_flags(terminated, truncated))
        return info

    def render(self):
        self._available()
        return self.physics.render()

    def close(self):
        if self.physics is not None:
            self.physics.close()
        self._closed = True
