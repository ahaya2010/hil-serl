"""Backend boundary: prepare, start, observe, command, stop, gripper, close.

The synthetic backend checks plumbing only. FR3 reuses the existing native
watchdogs/limits and never modifies payload, performs recovery or homes joints.
"""

import os
from pathlib import Path
from queue import Empty, Queue
from threading import Lock
import time

import numpy as np

from nubelax.policy_schema import pack_state, shift_wrench
from tabletop_pick.cameras import crop_rgb
from .hil_contract import CAMERAS
from .mouse import MouseSample, SpaceMouseInput
from .sources import NativeBridge, Worker, native_environment, realsense_worker, zed_worker
from .timing import Aligner, SensorBuffer, TimingError


class SyntheticBackend:
    simulated = True

    def __init__(self, config):
        self.config = config
        self.position = np.array([.5, 0., .3])
        self.width = .04
        self.sequence = 0
        self.active = False
        self.mouse_action = np.zeros(6)
        self.buttons = (0, 0)

    def prepare(self):
        pass

    def start(self, directory):
        self.active = True

    def observe(self):
        stamp = time.monotonic_ns()
        obs = {'state': pack_state(self.position, np.eye(3), np.zeros(6), np.zeros(6), self.width)}
        obs.update({k: np.full((1, 128, 128, 3), (self.sequence + i * 50) % 255, np.uint8)
                    for i, k in enumerate(CAMERAS)})
        timing = dict(decision_monotonic_ns=stamp, timing_basis='synthetic_host',
                      exposure_synchronized=False, cameras={k: dict(sequence=self.sequence,
                      host_received_monotonic_ns=stamp, age_ms=0., repeated=False) for k in CAMERAS},
                      robot=dict(host_received_monotonic_ns=stamp, age_ms=0.),
                      gripper=dict(host_received_monotonic_ns=stamp, age_ms=0.), camera_receipt_skew_ms=0.)
        return obs, dict(timing=timing, robot_raw={'synthetic': True}), {}

    def mouse(self):
        stamp = time.monotonic_ns()
        return MouseSample(self.mouse_action.copy(), self.buttons, stamp, stamp)

    def command(self, action, enabled=True):
        if not self.active:
            raise RuntimeError('Backend is stopped')
        action = np.asarray(action)
        stamp = time.monotonic_ns()
        self.position += action[:3] * .00025
        self.sequence += 1
        return dict(sequence=self.sequence, accepted_sequence=self.sequence,
                    sent_monotonic_ns=stamp, accepted_monotonic_ns=stamp,
                    accepted=True, sent_to_robot=False, action=action.tolist(), enabled=enabled)

    def gripper(self, command):
        if self.active:
            raise RuntimeError('Gripper changes are only allowed outside an episode/reset jog')
        self.width = .08 if command == 'open' else .04

    def stop(self):
        self.active = False

    def close(self):
        self.stop()


class FR3Backend:
    simulated = False

    def __init__(self, config):
        self.config = config
        self.buffer = SensorBuffer(capacity=64)
        self.workers = []
        self.bridge = None
        self.sequence = 0
        self.lock = Lock()
        self.latest_mouse = MouseSample(np.zeros(6), (0, 0), 0, 0)
        self.gripper_state = None
        self.gripper_busy = False
        self.gripper_requests = Queue(maxsize=1)
        self.gripper_device = None

    def prepare(self):
        if self.workers:
            self.check()
            return
        if not os.environ.get('FR3_ROBOT_HOST'):
            raise ValueError('Set FR3_ROBOT_HOST in your shell')
        binary = Path(self.config['native_dir']) / 'native/fr3_usb_bridge'
        if not binary.is_file():
            raise FileNotFoundError(binary)
        for name in CAMERAS[:2]:
            self.workers.append(realsense_worker(self.buffer, self.config['cameras'][name]['serial'], name))
        self.workers.append(zed_worker(self.buffer, self.config['cameras']['side_policy']['serial']))

        def mouse_reader(stop):
            mouse = SpaceMouseInput()
            try:
                while not stop.is_set():
                    sample = mouse.poll()
                    with self.lock:
                        self.latest_mouse = sample
                    stop.wait(.005)
            finally:
                mouse.close()

        def gripper_reader(stop):
            import pylibfranka
            gripper = pylibfranka.Gripper(os.environ['FR3_ROBOT_HOST'])
            self.gripper_device = gripper
            parameters = self.config['gripper']
            try:
                while not stop.is_set():
                    try:
                        request = self.gripper_requests.get_nowait()
                    except Empty:
                        request = None
                    if request is not None:
                        if request == 'open':
                            ok = gripper.move(parameters['open_width_m'], parameters['speed_m_s'])
                        else:
                            ok = gripper.grasp(parameters['grasp_width_m'], parameters['speed_m_s'],
                                parameters['force_n'], parameters['epsilon_inner_m'], parameters['epsilon_outer_m'])
                        if not ok:
                            raise RuntimeError('Gripper command failed: ' + request)
                    state = gripper.read_once()
                    stamp = time.monotonic_ns()
                    width = float(state.width)
                    if not np.isfinite(width) or not 0 <= width <= float(state.max_width):
                        raise ValueError('Invalid measured gripper width')
                    with self.lock:
                        self.gripper_state = dict(width_m=width, max_width_m=float(state.max_width),
                            is_grasped=bool(state.is_grasped), received_ns=stamp)
                        if request is not None:
                            self.gripper_busy = False
                    stop.wait(.05)
            finally:
                gripper.stop()

        self.workers.extend([Worker(mouse_reader, 'hil-mouse'), Worker(gripper_reader, 'hil-gripper')])
        deadline = time.monotonic() + 25
        while True:
            self.check()
            if all(self.buffer.snapshot(time.monotonic_ns()).get(k) for k in CAMERAS) and self.gripper_state:
                break
            if time.monotonic() > deadline:
                raise TimeoutError('Cameras/gripper did not become ready')
            time.sleep(.02)
        history = self.buffer.snapshot(time.monotonic_ns())
        for name in CAMERAS:
            crop_rgb(history[name][-1].data['rgb'], self.config.get('rois', {}).get(name))

    def check(self):
        for worker in self.workers:
            worker.check()
        if self.bridge:
            self.bridge.worker.check()

    def start(self, directory):
        self.check()
        if self.gripper_busy:
            raise RuntimeError('Wait for the gripper operation to complete')
        # New robot session has a new device clock/sequence; retain camera history.
        self.buffer = self._fresh_robot_history()
        self.aligner = Aligner(cameras=CAMERAS, **self.config.get('timing_limits', {}))
        self.bridge = NativeBridge(self.buffer, Path(self.config['native_dir'])/'native/fr3_usb_bridge',
            Path(directory)/'native.log', native_environment(self.config['native_dir']), self.config['limits_path'])
        self.sequence = 0
        deadline = time.monotonic() + 15
        while True:
            self.check()
            if self.buffer.snapshot(time.monotonic_ns()).get('robot'):
                self.command(np.zeros(6), enabled=False)
                try:
                    self.observe()
                    return
                except TimingError:
                    pass
            if time.monotonic() > deadline:
                raise TimeoutError('No aligned observation during controller startup')
            time.sleep(.05)

    def _fresh_robot_history(self):
        # Camera workers retain this object; clear only the stopped robot source.
        self.buffer.clear_source('robot')
        return self.buffer

    def mouse(self):
        self.check()
        with self.lock:
            return self.latest_mouse

    def observe(self):
        self.check()
        with self.lock:
            gripper = dict(self.gripper_state or {})
        stamp = time.monotonic_ns()
        state, frames, timing = self.aligner.select(self.buffer, stamp)
        age = (stamp - gripper.get('received_ns', 0)) / 1e6
        if not 0 <= age <= 150:
            raise TimingError('Stale/future gripper feedback')
        config = self.config
        ee = np.asarray(state.data['O_T_EE']).reshape(4, 4, order='F')
        tcp = ee @ np.asarray(config['EE_T_TCP']).reshape(4, 4, order='F')
        sensor = ee @ np.asarray(state.data['EE_T_K']).reshape(4, 4, order='F')
        twist = np.asarray(state.data['O_dP_EE']).copy()
        twist[:3] += np.cross(twist[3:], tcp[:3, 3] - ee[:3, 3])
        wrench = shift_wrench(np.asarray(state.data['K_F_ext_hat_K']) - config['wrench_bias_K'], sensor, tcp[:3, 3])
        obs = dict(state=pack_state(tcp[:3, 3], tcp[:3, :3], twist, wrench, gripper['width_m']))
        raw = {}
        for name, frame in frames.items():
            obs[name] = crop_rgb(frame.data['rgb'], config.get('rois', {}).get(name))
            if config.get('save_raw', False):
                for key in ('rgb', 'depth_raw'):
                    if key in frame.data:
                        raw[name + '_' + key] = frame.data[key]
        timing['gripper'] = dict(host_received_monotonic_ns=gripper['received_ns'], age_ms=age,
                                sampling='independent read, latest causal feedback')
        meta = dict(timing=timing, robot_raw=state.data, gripper=gripper,
            camera_extra={k: {name: value for name, value in frame.data.items()
                              if not isinstance(value, np.ndarray)} for k, frame in frames.items()})
        return obs, meta, raw

    def command(self, action, enabled=True):
        self.check()
        sequence = self.sequence
        self.sequence += 1
        request = self.bridge.command(sequence, action, enabled)
        ack = self.bridge.acknowledgement(sequence)
        if ack.get('accepted_sequence') != sequence or ack.get('sent_monotonic_ns') != request['sent_monotonic_ns']:
            raise RuntimeError('Command acknowledgement mismatch')
        return {**request, **ack, 'accepted': True, 'sent_to_robot': True}

    def gripper(self, command):
        self.check()
        if self.bridge is not None or self.gripper_busy:
            raise RuntimeError('Stop reset jogging/episode and wait before changing the gripper')
        with self.lock:
            self.gripper_busy = True
        self.gripper_requests.put_nowait(command)

    def stop(self):
        if self.bridge:
            bridge, self.bridge = self.bridge, None
            bridge.close()

    def close(self):
        errors = []
        try:
            self.stop()
        except Exception as error:
            errors.append(error)
        # libfranka::Gripper methods are threadsafe. Stop a blocking grasp/move
        # before joining its worker; a quit must not wait for the grasp to finish.
        for worker in self.workers:
            worker.stop.set()
        if self.gripper_device is not None:
            try:
                self.gripper_device.stop()
            except Exception as error:
                errors.append(error)
        for worker in reversed(self.workers):
            try:
                worker.close()
                worker.check()
            except Exception as error:
                errors.append(error)
        self.workers.clear()
        self.gripper_device = None
        if errors:
            raise RuntimeError('; '.join(map(str, errors)))
