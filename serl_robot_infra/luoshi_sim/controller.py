"""Bounded Cartesian delta references, DLS IK and torque-limited joint PD."""

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def pose(data, name):
    site = data.site(name)
    return site.xpos.copy(), site.xmat.reshape(3, 3).copy()


def solve_ik(model, side, position, rotation, initial=None, site='tcp'):
    """Reset/calibration only; stepping the environment never teleports joints."""
    scratch = mujoco.MjData(model)
    indices = np.array([model.joint(f'{side}_joint{i}').qposadr[0] for i in range(1, 8)])
    low, high = model.jnt_range[indices].T
    def residual(q):
        scratch.qpos[indices] = q
        mujoco.mj_kinematics(model, scratch)
        p, r = pose(scratch, f'{side}_{site}')
        return np.r_[p - position, .15 * Rotation.from_matrix(rotation @ r.T).as_rotvec()]
    seeds = [initial] if initial is not None else [np.array([.5, .8, 0., 1., 0., -.5, 0.])]
    rng = np.random.default_rng(319)
    seeds += [rng.uniform(low * .6, high * .6) for _ in range(16)]
    best = None
    for seed in seeds:
        result = least_squares(residual, np.clip(seed, low + .001, high - .001),
                               bounds=(low + .001, high - .001), max_nfev=180,
                               ftol=1e-10, xtol=1e-10, gtol=1e-10)
        if best is None or np.linalg.norm(result.fun) < np.linalg.norm(best.fun):
            best = result
        if np.linalg.norm(result.fun) < 1e-7:
            break
    if np.linalg.norm(best.fun) > 1e-4:
        raise ValueError(f'{side}: IK error {best.fun}')
    return best.x


class DualController:
    translation_scale = .006
    rotation_scale = .035

    def __init__(self, model, data, workspace_low=None, workspace_high=None):
        self.model, self.data = model, data
        self.workspace_low = np.asarray(workspace_low if workspace_low is not None else [-.65, -.15, .86])
        self.workspace_high = np.asarray(workspace_high if workspace_high is not None else [.65, .7, 1.65])
        self.scratch = mujoco.MjData(model)
        self.jacp, self.jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
        self.kp = np.tile([350, 350, 250, 250, 100, 70, 70], 2)
        self.kd = np.tile([30, 30, 22, 22, 9, 7, 7], 2)
        self.reset()

    def reset(self):
        self.qref = self.data.qpos.copy()
        self.qref_velocity = np.zeros_like(self.qref)
        self.targets = {s: pose(self.data, f'{s}_tcp') for s in ('left', 'right')}

    def accept(self, action):
        action = np.asarray(action, dtype=float)
        if action.shape != (12,) or not np.isfinite(action).all():
            raise ValueError('Action must be a finite 12-vector')
        action = np.clip(action, -1., 1.)
        self.scratch.qpos[:] = self.qref
        for arm, side in enumerate(('left', 'right')):
            sl = slice(arm * 7, (arm + 1) * 7)
            a = action[arm * 6:arm * 6 + 6]
            current_p, current_r = pose(self.data, f'{side}_tcp')
            # Each delta starts from measured pose, preventing integral windup.
            target_p = np.clip(current_p + a[:3] * self.translation_scale,
                               self.workspace_low, self.workspace_high)
            target_r = Rotation.from_rotvec(a[3:] * self.rotation_scale).as_matrix() @ current_r
            self.targets[side] = (target_p, target_r)
            for _ in range(5):
                mujoco.mj_forward(self.model, self.scratch)
                p, r = pose(self.scratch, f'{side}_tcp')
                mujoco.mj_jacSite(self.model, self.scratch, self.jacp, self.jacr,
                                  self.model.site(f'{side}_tcp').id)
                jac = np.vstack((self.jacp[:, sl], self.jacr[:, sl]))
                error = np.r_[target_p - p, Rotation.from_matrix(target_r @ r.T).as_rotvec()]
                delta = jac.T @ np.linalg.solve(jac @ jac.T + np.eye(6) * 1e-5, error)
                self.scratch.qpos[sl] += np.clip(delta, -.04, .04)
                self.scratch.qpos[sl] = np.clip(self.scratch.qpos[sl],
                    self.model.jnt_range[sl, 0] + .01, self.model.jnt_range[sl, 1] - .01)
        # <= 1 rad/s joint reference movement per 20 Hz command.
        delta = np.clip(self.scratch.qpos - self.qref, -.05, .05)
        self.qref += delta
        self.qref_velocity = delta / .05
        return action.astype(np.float32)

    def update(self):
        torque = self.kp * (self.qref - self.data.qpos) - self.kd * self.data.qvel + self.data.qfrc_bias
        self.data.ctrl[:] = np.clip(torque, self.model.actuator_ctrlrange[:, 0],
                                   self.model.actuator_ctrlrange[:, 1])
