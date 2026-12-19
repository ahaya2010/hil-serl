"""Cartesian impedance with bounded references and joint torque slew limits."""

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from nubelax.policy_schema import accept_action, fixture_transform


def rotation_error(target, current):
    """Base-frame rotvec, consistent with left-multiplied commands."""
    return Rotation.from_matrix(target @ current.T).as_rotvec()


def limit_norm(value, maximum):
    return value * min(1.0, maximum / max(np.linalg.norm(value), 1e-12))


class CartesianImpedance:
    def __init__(self, model, data, site_id, config):
        self.model, self.data, self.site_id = model, data, site_id
        self.config = config
        self.jacp = np.zeros((3, model.nv))
        self.jacr = np.zeros((3, model.nv))
        self.reset()

    def pose(self):
        return (self.data.site_xpos[self.site_id].copy(),
                self.data.site_xmat[self.site_id].reshape(3, 3).copy())

    def reset(self):
        self.target_pos, self.target_rot = self.pose()
        self.nominal_q = self.data.qpos.copy()
        self.last_torque = self.data.qfrc_bias.copy()

    def accept(self, action):
        pos, rot = self.pose()
        executed, self.target_pos, self.target_rot = accept_action(
            action, pos, rot, fixture_transform(self.config),
            self.config['workspace_low'], self.config['workspace_high'],
            self.config['action_scale'])
        return executed

    def update(self):
        c, m, d = self.config, self.model, self.data
        pos, rot = self.pose()
        dp = limit_norm(self.target_pos - pos, c['reference_translation_limit'])
        dr = limit_norm(rotation_error(self.target_rot, rot), c['reference_rotation_limit'])
        mujoco.mj_jacSite(m, d, self.jacp, self.jacr, self.site_id)
        jac = np.vstack((self.jacp, self.jacr))
        velocity = jac @ d.qvel
        wrench = np.array(c['stiffness']) * np.r_[dp, dr] - np.array(c['damping']) * velocity
        # Kinematic nullspace projection; not a dynamically consistent projector.
        null = np.eye(m.nv) - np.linalg.pinv(jac, rcond=1e-4) @ jac
        posture = c['nullspace_stiffness'] * (self.nominal_q - d.qpos) - c['nullspace_damping'] * d.qvel
        torque = jac.T @ wrench + null @ posture + d.qfrc_bias
        limits = np.array(c['torque_limits'])
        slew = np.array(c['torque_rate_limits']) * m.opt.timestep
        torque = np.clip(torque, self.last_torque - slew, self.last_torque + slew)
        torque = np.clip(torque, -limits, limits)
        d.ctrl[:] = torque
        self.last_torque = torque.copy()
        return np.r_[pos + dp, Rotation.from_matrix(Rotation.from_rotvec(dr).as_matrix() @ rot).as_quat(), torque]
