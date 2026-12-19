"""Two physical USB stations with continuous, non-resetting phase transitions."""

import copy
from pathlib import Path
import uuid

import gymnasium as gym
import numpy as np
from scipy.spatial.transform import Rotation

from nubelax.policy_schema import ACTION_SCALE, fixture_transform, transition_flags
from .insertion_env import NubelaXSimEnv
from .task import InsertionTask
from .usb_task import usb_geometry


DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / 'configs/sim_usb_dual.json'


class DualUSBEnv(NubelaXSimEnv):
    def __init__(self, target_port='A', config_path=None, **kwargs):
        if target_port not in ('A', 'B'):
            raise ValueError('Target must be A or B')
        self.active_port = self.reset_port = target_port
        super().__init__(config_path or DEFAULT_CONFIG, **kwargs)
        if self.spec_only:
            return
        b = self.config['additional_usb_sockets'][0]
        self.nominal_ports = {
            'A': (np.array(self.config['hole_center']), self.config['fixture_quaternion_xyzw'], 'hole_fixture'),
            'B': (np.array(b['position']), b['quaternion_xyzw'], b['name']),
        }
        self.port_configs = {}
        self.arm_bodies = {self.physics.model.body(f'fr3_link{i}').id for i in range(1, 8)}
        self.local_episode_steps = self.config['dual_usb']['local_episode_steps']
        self.mode = 'insertion'
        self.last_reason = 'reset'
        self.reset_count = 0

    @property
    def target_config(self):
        return self.port_configs[self.active_port]

    def reset(self, *, seed=None, options=None):
        self._available()
        gym.Env.reset(self, seed=seed)
        self.episode_seed = int(seed) if seed is not None else int(self.np_random.integers(2**31))
        rng = np.random.default_rng(self.episode_seed)
        options = dict(options or {})
        if set(options) - {'fixed_scene', 'tip_offset', 'orientation_offset'}:
            raise ValueError('Unknown dual USB reset options')
        self.active_port = self.reset_port
        self.episode_id = uuid.uuid4().hex
        self._intervention = None
        self._needs_reset = True
        offsets = {}
        for name, (center, quaternion, body) in self.nominal_ports.items():
            offset = np.r_[rng.uniform(-self.config['task']['socket_xy_m'],
                                      self.config['task']['socket_xy_m'], 2), 0.]
            if options.get('fixed_scene'):
                offset[:] = 0
            rotation = Rotation.from_quat(quaternion).as_matrix()
            position = center + rotation @ offset
            self.physics.model.body(body).pos[:] = position
            c = copy.deepcopy(self.config)
            c.update(hole_center=position.tolist(), fixture_quaternion_xyzw=quaternion)
            self.port_configs[name] = c
            offsets[name] = offset.tolist()
        jitter = self.config['task']['reset_xy_m']
        tip = options.get('tip_offset', [*rng.uniform(-jitter, jitter, 2), 0.])
        tilt = options.get('orientation_offset', [*rng.uniform(-self.config['task']['reset_tilt_rad'],
                                                              self.config['task']['reset_tilt_rad'], 2), 0.])
        self.randomization = dict(socket_offsets=offsets, tip_offset=list(tip), orientation_offset=list(tilt))
        self.task = InsertionTask(self.target_config)
        # Only initial/training reset runs IK. Reset pose is independent of the
        # randomized socket; normal continuous cycling never calls this method.
        p = self.physics
        anchor = p.config['hole_center'], p.config['fixture_quaternion_xyzw']
        p.config['hole_center'] = self.nominal_ports[self.active_port][0].tolist()
        p.config['fixture_quaternion_xyzw'] = self.nominal_ports[self.active_port][1]
        try:
            obs, info = p.reset(seed=self.episode_seed,
                                options={'tip_offset': tip, 'orientation_offset': tilt})
        finally:
            p.config['hole_center'], p.config['fixture_quaternion_xyzw'] = anchor
        self.mode, self.last_reason = 'insertion', 'running'
        self.insertion_steps = 0
        self.reset_count += 1
        self._needs_reset = False
        return obs, self._info(info, False, False, 'none', None)

    def geometry(self):
        pos, rot = self.physics.controller.pose()
        return usb_geometry(pos, rot, self.target_config)

    def _substep(self, force):
        p = self.physics
        for index, contact in enumerate(p.data.contact):
            bodies = p.model.geom_bodyid[[contact.geom1, contact.geom2]]
            if any(int(b) in self.arm_bodies for b in bodies):
                wrench = np.zeros(6)
                p.mj.mj_contactForce(p.model, p.data, index, wrench)
                if np.linalg.norm(wrench[:3]) > .1:
                    return 'arm_collision'
        if self.mode != 'insertion':
            return 'running'
        penetration = min((contact.dist for contact in p.data.contact
                           if p.tool_id in p.model.geom_bodyid[[contact.geom1, contact.geom2]]), default=0.)
        direction = -fixture_transform(self.target_config)[:3, 2]
        speed = np.dot(p.executed_action[:3] * ACTION_SCALE[:3] / .05, direction)
        return self.task.update(float(p.data.time), self.geometry(), force, speed, penetration)

    def _info(self, info, terminated, truncated, source, command_time):
        info = super()._info(info, terminated, truncated, source, command_time)
        info.update(phase='USB-dual', active_port=self.active_port, controller_phase=self.mode,
                    reset_count=self.reset_count)
        return info

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        if self.mode == 'insertion':
            self.insertion_steps += 1
            if self.insertion_steps >= self.local_episode_steps and not terminated:
                truncated = True
                self._needs_reset = self.physics._needs_reset = True
                info.update(termination_reason='time_limit', **transition_flags(terminated, truncated))
        self.last_reason = info['termination_reason']
        return obs, reward, terminated, truncated, info

    def begin_motion(self):
        if self.last_reason not in ('running', 'success'):
            raise RuntimeError(f'Cannot continue after {self.last_reason}')
        self.mode = 'motion'
        self._needs_reset = self.physics._needs_reset = False

    def begin_insertion(self, port):
        if port not in self.nominal_ports or self.last_reason not in ('running', 'success'):
            raise RuntimeError('Invalid station switch or preceding fault')
        self.active_port = port
        self.task = InsertionTask(self.target_config)
        self.insertion_steps = 0
        self.mode = 'insertion'
        self._needs_reset = self.physics._needs_reset = False

    def expert_action(self, tip_z):
        """Privileged expert for data collection/physics preflight only."""
        frame = fixture_transform(self.target_config)
        rotation = frame[:3, :3] @ Rotation.from_euler('x', np.pi).as_matrix()
        target = frame[:3, 3] + frame[:3, :3] @ [0, 0, self.config['peg_length'] + tip_z]
        return pose_action(self.physics, target, rotation, translation_speed=.3, rotation_speed=.2)


def pose_action(physics, target, rotation, translation_speed=.8, rotation_speed=.6):
    pos, rot = physics.controller.pose()
    return np.r_[np.clip((np.asarray(target)-pos)/ACTION_SCALE[:3], -translation_speed, translation_speed),
                 np.clip(Rotation.from_matrix(rotation @ rot.T).as_rotvec()/ACTION_SCALE[3:],
                         -rotation_speed, rotation_speed)].astype(np.float32)
