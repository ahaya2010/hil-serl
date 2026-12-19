"""Simulation-only calibrated-fixture approach and explicit local-policy handoff.

This is neither image pose estimation nor a planner for arbitrary robot homes.
The two approved candidate waypoints are validated by physics on every step.
"""

import numpy as np
import mujoco
from scipy.spatial.transform import Rotation

from .controller import pose, solve_ik
from .scene import PLUG_LENGTH
from .table_task import TASK

READY_TCP = np.array([.035, .40, .93])
HANDOFF_GAP_M = .037


def handoff_measurements(env):
    geometry = env.geometry()
    _, rotation = pose(env.data, 'left_tcp')
    _, socket_rotation = pose(env.data, 'socket_mouth')
    expected = socket_rotation @ Rotation.from_euler('y', np.pi).as_matrix()
    angle = float(np.linalg.norm(Rotation.from_matrix(expected @ rotation.T).as_rotvec()))
    speed = float(np.max(np.abs(env.data.qvel[:7])))
    passed = (.025 <= -geometry['depth_m'] <= .050 and geometry['lateral_m'] <= .018
              and angle <= np.deg2rad(4) and speed < .03)
    return dict(passed=bool(passed), tip_gap_m=-geometry['depth_m'],
                lateral_m=geometry['lateral_m'], orientation_error_rad=angle,
                max_joint_speed_rad_s=speed)


def initialize_ready(env, seed):
    if env.task_name != 'table72':
        raise ValueError('Only the fixed-table fixture approach has been validated')
    env.reset(seed=seed, options={'spread': 0})
    desired = Rotation.from_euler('xyz', TASK['left_initial_rpy_deg'], degrees=True).as_matrix()
    env.data.qpos[:7] = solve_ik(env.model, 'left', READY_TCP, desired, env.nominal_q[:7])
    env.data.qvel[:] = 0
    mujoco.mj_forward(env.model, env.data)
    env.controller.reset()
    env.previous_potential = env.potential(env.geometry())
    return env.observation()


class FixtureApproach:
    def __init__(self):
        socket = np.array(TASK['socket_mouth_world_m'])
        self.targets = [socket + [0, 0, PLUG_LENGTH + .12],
                        socket + [0, 0, PLUG_LENGTH + HANDOFF_GAP_M]]
        self.rotation = Rotation.from_euler('xyz', TASK['left_initial_rpy_deg'], degrees=True).as_matrix()
        self.index = self.stable = 0
        self.complete = False

    def action(self, env):
        if self.complete:
            return np.zeros(12, np.float32)
        p, r = pose(env.data, 'left_tcp')
        target = self.targets[self.index]
        error = Rotation.from_matrix(self.rotation @ r.T).as_rotvec()
        close = np.linalg.norm(target-p) < .0005 and np.linalg.norm(error) < .01
        self.stable = self.stable + 1 if close and np.max(np.abs(env.data.qvel[:7])) < .03 else 0
        if self.stable >= 4:
            if self.index == len(self.targets)-1:
                if not handoff_measurements(env)['passed']:
                    raise RuntimeError('Coarse pose outside validated local-policy envelope')
                self.complete = True
            else:
                self.index += 1
                self.stable = 0
            return np.zeros(12, np.float32)
        action = np.zeros(12, np.float32)
        action[:3] = np.clip((target-p)/env.controller.translation_scale, -.15, .15)
        action[3:6] = np.clip(error/env.controller.rotation_scale, -.15, .15)
        return action
