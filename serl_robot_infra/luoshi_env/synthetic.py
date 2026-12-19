"""Deterministic dual-arm I/O simulation; explicitly NOT AR-5 rigid-body physics."""

import copy
import time

import numpy as np
from scipy.spatial.transform import Rotation

from usb_insertion.mouse import MouseSample
from .contract import ARMS, CAMERAS, finite, pack_state


class SyntheticBackend:
    simulated = True
    gripper_busy = False

    def __init__(self, config):
        self.config = config
        self.active = False
        self.sequence = 0
        self.epoch = 0
        self.mouse_action = np.zeros(12)
        self.buttons = {arm: (0, 0) for arm in ARMS}
        self.states = {}
        self.grippers = {}
        for arm in ARMS:
            pose = np.eye(4)
            pose[:3, 3] = [.4, 0., .3]
            self.states[arm] = dict(q=np.zeros(7), dq=np.zeros(7), tcp_pose=pose,
                                    reference_pose=pose.copy(), joint_reference=np.zeros(7),
                                    reference_velocity=np.zeros(7))
            self.grippers[arm] = dict(position_normalized=.5, position_valid=True,
                position_raw=500, width_m=None, width_valid=False, initialized=True)

    def prepare(self):
        pass

    def check(self):
        pass

    def start(self, directory=None):
        self.epoch = 0
        self.active = True

    def mouse(self):
        stamp = time.monotonic_ns()
        return {arm: MouseSample(self.mouse_action[i*6:(i+1)*6].copy(), self.buttons[arm], stamp, stamp)
                for i, arm in enumerate(ARMS)}

    def observe(self):
        stamp = time.monotonic_ns()
        obs = {'state': pack_state(self.states, self.grippers, self.config['world_T_base'])}
        obs.update({key: np.full((1, 128, 128, 3), (self.sequence + i*70) % 256, np.uint8)
                    for i, key in enumerate(CAMERAS)})
        timing = dict(decision_monotonic_ns=stamp, timing_basis='synthetic_host',
            exposure_synchronized=False, arm_receipt_skew_ms=0., camera_receipt_skew_ms=0.,
            arms={arm: dict(host_received_monotonic_ns=stamp, age_ms=0.) for arm in ARMS},
            grippers={arm: dict(host_received_monotonic_ns=stamp, age_ms=0.) for arm in ARMS},
            cameras={key: dict(sequence=self.sequence, host_received_monotonic_ns=stamp,
                age_ms=0., repeated=False) for key in CAMERAS})
        return obs, dict(timing=timing, robot_raw={arm: {k: np.asarray(v).tolist()
            for k, v in state.items()} for arm, state in self.states.items()},
            grippers=copy.deepcopy(self.grippers), wrench_available=False), {}

    def command(self, action, *, source='human', epoch=0):
        if not self.active:
            raise RuntimeError('Backend stopped')
        action = finite(action, (12,), 'command')
        if np.any(np.abs(action) > 1) or epoch < self.epoch:
            raise ValueError('Invalid bounded action/control epoch')
        self.epoch = epoch
        sent = time.monotonic_ns()
        scale = np.asarray(self.config['driver']['action_scale'])
        for i, arm in enumerate(ARMS):
            delta = action[i*6:(i+1)*6] * scale
            state = self.states[arm]
            state['tcp_pose'][:3, 3] += delta[:3]
            state['tcp_pose'][:3, :3] = Rotation.from_rotvec(delta[3:]).as_matrix() @ state['tcp_pose'][:3, :3]
            state['reference_pose'] = state['tcp_pose'].copy()
            state['q'][:6] += delta
            state['dq'][:6] = delta * 20
            state['joint_reference'] = state['q'].copy()
            state['reference_velocity'] = state['dq'].copy()
        self.sequence += 1
        dispatched = time.monotonic_ns()
        return dict(sequence=self.sequence, accepted_sequence=self.sequence, accepted=True,
            sent_monotonic_ns=sent, accepted_monotonic_ns=dispatched,
            sent_to_robot=False, action=action.tolist(), source=source, control_epoch=epoch,
            arms={arm: dict(sequence=self.sequence, dispatched_monotonic_ns=dispatched,
                dispatched_to_sdk=False, control_epoch=epoch) for arm in ARMS})

    def gripper(self, command, arm='left'):
        if self.active or arm not in ARMS or command not in ('open', 'close', 'initialize'):
            raise RuntimeError('Select an arm and stop the episode before gripper operation')
        if command == 'initialize':
            self.grippers[arm]['initialized'] = True
            return
        raw = 1000 if command == 'open' else 0
        self.grippers[arm].update(position_raw=raw, position_normalized=raw/1000.)

    def stop(self):
        self.active = False
        for state in self.states.values():
            state['dq'][:] = 0

    def close(self):
        self.stop()
