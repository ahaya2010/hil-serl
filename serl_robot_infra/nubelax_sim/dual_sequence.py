"""Continuous A-in/out, B-in/out cycles; trained insertion and explicit transit."""

import hashlib

import numpy as np
from scipy.spatial.transform import Rotation

from .dual_usb import pose_action


class DualUSBSequence:
    def __init__(self, env, action_fn, before_step=None, after_step=None):
        self.env = env
        self.action_fn = action_fn
        self.before_step = before_step
        self.after_step = after_step
        self.obs = env.physics._observation()
        self.steps = 0
        self.round = 1
        self.station = 'A'
        self.completed = []
        self.completed_rounds = 0
        self.phase = 'READY'
        self.postures = {port: self._posture_reference(*self.staging(port)) for port in 'AB'}

    def _posture_reference(self, target, rotation):
        """Plan nullspace references in separate scratch data, never live qpos."""
        from .controller import limit_norm
        p = self.env.physics
        scratch = p.mj.MjData(p.model)
        scratch.qpos[:] = [0, -.4, 0, -2.2, 0, 1.8, .785398]
        jp, jr = np.zeros((3, p.model.nv)), np.zeros((3, p.model.nv))
        for _ in range(500):
            p.mj.mj_forward(p.model, scratch)
            pos = scratch.site_xpos[p.tcp_id]
            rot = scratch.site_xmat[p.tcp_id].reshape(3, 3)
            error = np.r_[target-pos, Rotation.from_matrix(rotation @ rot.T).as_rotvec()]
            if np.linalg.norm(error[:3]) < 1e-6 and np.linalg.norm(error[3:]) < 1e-5:
                return scratch.qpos.copy()
            p.mj.mj_jacSite(p.model, scratch, jp, jr, p.tcp_id)
            jac = np.vstack((jp, jr))
            delta = jac.T @ np.linalg.solve(jac @ jac.T + 1e-5*np.eye(6), error)
            scratch.qpos[:] = np.clip(scratch.qpos+limit_norm(delta, .1),
                                      p.model.jnt_range[:, 0]+.02, p.model.jnt_range[:, 1]-.02)
        raise RuntimeError('Cannot plan a station posture reference')

    def _step(self, action, phase, source):
        self.phase = phase
        if self.before_step:
            self.before_step(self)
        p = self.env.physics
        before = self.obs
        old_time, old_q = float(p.data.time), p.data.qpos.copy()
        self.obs, _, terminated, truncated, info = self.env.step(action)
        self.steps += 1
        if self.env.reset_count != 1 or not np.isclose(p.data.time-old_time, info['substeps']*.001, atol=1e-9):
            raise AssertionError('A continuous run must not reset or jump simulation time')
        row = dict(step=self.steps, round=self.round, station=self.station, phase=phase, source=source,
                   simulation_time=float(p.data.time), substeps=info['substeps'],
                   action=np.asarray(action).tolist(), executed_action=info['executed_action'].tolist(),
                   qpos=p.data.qpos.tolist(), maximum_joint_delta=float(np.max(np.abs(p.data.qpos-old_q))),
                   reason=info['termination_reason'], geometry=info['geometry'], peak_force_N=info['peak_force'])
        if source == 'bc':
            row['input_sha256'] = hashlib.sha256(b''.join(before[k].tobytes() for k in sorted(before))).hexdigest()
        if self.after_step:
            self.after_step(self, row, before)
        if (terminated or truncated) and info['termination_reason'] != 'success':
            raise RuntimeError(f'{phase} at {self.station}: {info["termination_reason"]}')
        return info

    def _move(self, target, rotation, phase, speed=.8):
        held = 0
        for _ in range(650):
            action = pose_action(self.env.physics, target, rotation, translation_speed=speed,
                                 rotation_speed=1.)
            self._step(action, phase, 'pose_feedback')
            pos, rot = self.env.physics.controller.pose()
            aligned = (np.linalg.norm(np.asarray(target)-pos) < .00025 and
                       np.linalg.norm(Rotation.from_matrix(rotation @ rot.T).as_rotvec()) < .0025 and
                       np.linalg.norm(self.obs['state'][0, 6:9]) < .001)
            held = held+1 if aligned else 0
            if held >= 6:
                return
        pos, rot = self.env.physics.controller.pose()
        raise RuntimeError(f'{phase} did not settle at {self.station}: position_error='
                           f'{np.asarray(target)-pos}, rotation_error='
                           f'{Rotation.from_matrix(rotation @ rot.T).as_rotvec()}, '
                           f'qpos={self.env.physics.data.qpos}')

    def staging(self, port):
        center, quaternion, _ = self.env.nominal_ports[port]
        rotation = Rotation.from_quat(quaternion).as_matrix()
        position = center + rotation[:, 2] * (self.env.config['peg_length'] +
                                             self.env.config['dual_usb']['staging_clearance_m'])
        return position, rotation @ Rotation.from_euler('x', np.pi).as_matrix()

    def run(self, cycles):
        if cycles < 1 or self.env.reset_count != 1 or self.env.active_port != 'A':
            raise ValueError('Start exactly once at A with a positive cycle budget')
        self.env.begin_motion()
        self._move(*self.staging('A'), 'APPROACH_A', speed=.4)
        for cycle in range(1, cycles+1):
            self.round = cycle
            for port, next_port in [('A', 'B'), ('B', 'A')]:
                self.station = port
                self.env.begin_insertion(port)
                started = float(self.env.physics.data.time)
                success = False
                for _ in range(self.env.local_episode_steps):
                    action, source = self.action_fn(port, self.obs, self.env)
                    info = self._step(action, f'INSERT_{port}', source)
                    if info['succeed']:
                        success = True
                        result = dict(round=cycle, station=port, inserted=True, withdrawn=False,
                                      insertion_geometry=info['geometry'], insertion_seconds=float(self.env.physics.data.time)-started)
                        self.completed.append(result)
                        break
                if not success:
                    raise RuntimeError(f'Insertion did not finish at {port}')
                self.env.begin_motion()
                pos, rot = self.env.physics.controller.pose()
                target = pos - rot[:, 2] * self.env.config['dual_usb']['clearance_m']
                self._move(target, rot, f'WITHDRAW_{port}', speed=.5)
                clearance = -self.env.geometry()['depth_m']
                if clearance < .025:
                    raise AssertionError('Plug must physically clear the socket before transferring')
                result.update(withdrawn=True, withdrawal_clearance_m=clearance)
                # A torque-controller reference, not an assignment to live joints.
                # Match the elbow posture used when collecting each station.
                self.env.physics.controller.nominal_q = self.postures[next_port].copy()
                pos, rot = self.env.physics.controller.pose()
                lifted = pos.copy()
                lifted[2] = self.env.config['dual_usb']['transfer_height_m']
                self._move(lifted, rot, f'LIFT_FROM_{port}')
                position, rotation = self.staging(next_port)
                high = position.copy()
                high[2] = self.env.config['dual_usb']['transfer_height_m']
                self._move(high, rotation, f'TRANSFER_TO_{next_port}')
                self._move(position, rotation, f'APPROACH_{next_port}', speed=.5)
            self.completed_rounds = cycle
        return self.completed
