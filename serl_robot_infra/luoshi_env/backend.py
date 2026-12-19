"""Live acquisition composition. SDK, HID, camera and serial I/O are lazy."""

import copy
from dataclasses import replace
import math
import os
from queue import Empty, Queue
from threading import Event, Lock
import time

import numpy as np

from tabletop_pick.cameras import crop_rgb
from usb_insertion.mouse import MouseSample, SpaceMouseInput
from usb_insertion.sources import Worker, realsense_worker, zed_worker
from usb_insertion.timing import SensorBuffer
from .contract import ARMS, CAMERAS, pack_state, validate_config


def plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: plain(v) for key, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value


class _CameraSink:
    def __init__(self, buffer, name):
        self.buffer, self.name = buffer, name

    def append(self, sample):
        data = dict(sample.data, native_source=sample.source,
                    published_monotonic_ns=time.monotonic_ns())
        self.buffer.append(replace(sample, source=self.name, data=data))


class AR5Backend:
    simulated = False

    def __init__(self, config, *, driver=None, gripper_factory=None, camera_factory=None, mouse_factory=None):
        self.config = copy.deepcopy(config)
        self.driver = driver
        self.gripper_factory = gripper_factory
        self.camera_factory, self.mouse_factory = camera_factory, mouse_factory
        self.workers = []
        self.buffer = SensorBuffer(capacity=64)
        self.lock = Lock()
        self.closing = Event()
        self.gripper_states = {}
        self.gripper_devices = {}
        self.gripper_requests = {arm: Queue(maxsize=1) for arm in ARMS}
        self.busy = {arm: False for arm in ARMS}
        self.mouse_states = {arm: MouseSample(np.zeros(6), (0, 0), 0, 0) for arm in ARMS}
        self.previous_frames = {}
        self.frame_cache = {}
        self.active = False
        self.prepared = False
        self.fault = None
        self._gripper_events = []
        self.gripper_sequence = 0

    @property
    def gripper_busy(self):
        with self.lock:
            return any(self.busy.values())

    @property
    def gripper_events(self):
        """All explicit requests and their results, including out-of-episode events."""
        with self.lock:
            return copy.deepcopy(self._gripper_events)

    def _check_gripper_endpoints(self):
        endpoints = []
        for arm in ARMS:
            config = self.config['grippers'][arm]
            transport = config.get('transport', {})
            if transport.get('kind') != 'serial_rtu':
                raise ValueError('Backend supports separate host serial RTU gripper endpoints')
            port = transport.get('port') or os.environ.get(transport.get('port_env', ''))
            if not isinstance(port, str) or not port:
                raise ValueError(f'Set the {arm} gripper serial endpoint before preparation')
            endpoints.append(os.path.realpath(port))
            timeout = config.get('operation_timeout_s', 10.)
            settle = config.get('completion_settle_s', .06)
            tolerance = config.get('position_tolerance_raw', 5)
            if (isinstance(timeout, bool) or not isinstance(timeout, (int, float))
                    or not math.isfinite(timeout) or not .1 <= timeout <= 60):
                raise ValueError('Gripper operation timeout must be 0.1..60 seconds')
            if (isinstance(settle, bool) or not isinstance(settle, (int, float))
                    or not math.isfinite(settle) or not .02 <= settle <= 1):
                raise ValueError('Gripper completion settle must be 0.02..1 seconds')
            if type(tolerance) is not int or not 0 <= tolerance <= 20:
                raise ValueError('Gripper position tolerance must be 0..20 raw units')
        if endpoints[0] == endpoints[1]:
            # Separate AG instances each own an exclusive serial connection.
            # Different slave IDs alone do not make two concurrent bus owners safe.
            raise ValueError('Both grippers resolve to one serial bus; a shared-owner multiplexer is required')

    def prepare(self):
        if self.prepared:
            self.check()
            return
        validate_config(self.config, live=True)
        self._check_gripper_endpoints()
        if self.fault is not None:
            raise RuntimeError('Backend faulted; create a new session after reconciliation') from self.fault
        if self.driver is None:
            if os.environ.get('LUOSHI_HIL_EXECUTE') != '1':
                raise ValueError('Use explicit launcher --execute for live acquisition')
            from .arm_driver import DualArmDriver
            self.driver = DualArmDriver(self.config['driver'], execute=True)
        if self.gripper_factory is None:
            from .gripper import AG16095
            self.gripper_factory = AG16095
        try:
            self.driver.prepare()
            for name in CAMERAS:
                camera = self.config['cameras'][name]
                sink = _CameraSink(self.buffer, name)
                if self.camera_factory:
                    worker = self.camera_factory(sink, name, camera)
                elif camera['driver'] == 'realsense':
                    worker = realsense_worker(sink, camera['serial'], name)
                else:
                    worker = zed_worker(sink, camera['serial'])
                self.workers.append(worker)
            mouse_paths = self.config['teleop'].get('device_path_envs', {})
            paths = [os.environ.get(mouse_paths.get(arm, ''), '') for arm in ARMS]
            if self.config['teleop']['mouse_count'] == 2 and (not all(paths) or paths[0] == paths[1]):
                raise ValueError('Two mice require distinct device_path_envs left/right')
            for index, arm in enumerate(ARMS):
                self.workers.append(Worker(lambda stop, side=arm: self._gripper_loop(side, stop), 'ag-' + arm))
                if index < self.config['teleop']['mouse_count']:
                    path = paths[index] or None
                    self.workers.append(Worker(lambda stop, side=arm, p=path: self._mouse_loop(side, p, stop),
                                               'ar5-mouse-' + arm))
            deadline = time.monotonic() + 25
            while True:
                self.check()
                if all(self.buffer.snapshot(time.monotonic_ns()).get(name) for name in CAMERAS) and len(self.gripper_states) == 2:
                    break
                if time.monotonic() > deadline:
                    raise TimeoutError('Camera/gripper preparation timed out')
                time.sleep(.02)
            self.prepared = True
        except BaseException as error:
            try:
                self.close()
            except Exception as cleanup_error:
                raise error from cleanup_error
            raise

    def _mouse_loop(self, arm, path, stop):
        device = self.mouse_factory(path) if self.mouse_factory else SpaceMouseInput(device_path=path)
        try:
            while not stop.is_set():
                sample = device.poll()
                with self.lock:
                    self.mouse_states[arm] = sample
                stop.wait(.005)
        finally:
            device.close()

    def _gripper_loop(self, arm, stop):
        device = self.gripper_factory(self.config['grippers'][arm])
        with self.lock:
            self.gripper_devices[arm] = device
        event = None
        pending = None
        previous = None
        settle_started = None
        config = self.config['grippers'][arm]
        timeout = float(config.get('operation_timeout_s', 10.))
        settle = float(config.get('completion_settle_s', .06))
        tolerance = config.get('position_tolerance_raw', 5)
        try:
            if self.closing.is_set() or stop.is_set():
                return
            device.connect()  # read-only; initialization requires an explicit operator command.
            while not stop.is_set():
                try:
                    request = self.gripper_requests[arm].get_nowait()
                except Empty:
                    request = None
                if request:
                    if pending is not None:
                        raise RuntimeError('Multiple in-flight gripper requests')
                    event = request
                    previous = device.read_state()
                    with self.lock:
                        # Claim dispatch atomically with cancellation of queued
                        # requests. Never keep this lock across serial I/O.
                        if self.closing.is_set() or stop.is_set():
                            event.update(status='cancelled', cancelled_monotonic_ns=time.monotonic_ns())
                            break
                        self._require_gripper_command(previous, event['request'])
                        event.update(status='dispatching', dispatched_monotonic_ns=time.monotonic_ns(),
                                     before=plain(previous), observed_start=False)
                    operation = event['request']
                    response = device.initialize() if operation == 'initialize' else device.command(operation)
                    if response.get('register_acknowledged') is not True:
                        raise RuntimeError('Missing gripper register acknowledgement')
                    acknowledged = response.get('acknowledged_monotonic_ns')
                    if not isinstance(acknowledged, int) or not event['dispatched_monotonic_ns'] <= acknowledged <= time.monotonic_ns():
                        raise RuntimeError('Invalid gripper acknowledgement timestamp')
                    with self.lock:
                        event.update(status='awaiting_feedback', response=plain(response),
                                     acknowledged_monotonic_ns=acknowledged)
                    pending, settle_started = event, None
                state = device.read_state()
                self._validate_gripper_feedback(state)
                # Position feedback has calibrated meaning only after homing.
                state['position_valid'] = bool(state['initialized'])
                if pending is not None:
                    acknowledged = pending['acknowledged_monotonic_ns']
                    received = state['received_monotonic_ns']
                    if time.monotonic_ns() - acknowledged > timeout * 1e9:
                        raise TimeoutError('Gripper operation not physically confirmed before deadline')
                    if received > acknowledged:
                        observed_start = (state['moving'] or state['initialization_state'] == 2
                                          or state['position_raw'] != previous['position_raw']
                                          or state['grip_state'] != previous['grip_state']
                                          or state['initialized'] != previous['initialized'])
                        with self.lock:
                            pending['observed_start'] |= observed_start
                        operation = pending['request']
                        target = config.get(operation + '_position_raw')
                        if operation == 'initialize':
                            goal = state['initialized'] and pending['observed_start']
                        else:
                            at_target = abs(state['position_raw'] - target) <= tolerance
                            was_at_target = abs(previous['position_raw'] - target) <= tolerance
                            grasped = operation == 'close' and state['is_grasped']
                            prior_goal = (was_at_target or (operation == 'close' and previous['is_grasped']))
                            prior_goal = prior_goal and previous['target_position_raw'] == target
                            goal = (state['target_position_raw'] == target and (at_target or grasped)
                                    and (pending['observed_start'] or prior_goal))
                        complete = state['initialized'] and not state['moving'] and goal
                        if complete and not state['object_dropped']:
                            settle_started = received if settle_started is None else settle_started
                            if received - settle_started >= settle * 1e9:
                                with self.lock:
                                    pending.update(status='completed', completion_confirmed=True,
                                                   completed_monotonic_ns=received, after=plain(state))
                                    self.busy[arm] = False
                                pending = None
                        else:
                            settle_started = None
                        if state['object_dropped']:
                            raise RuntimeError('Gripper reported object dropped')
                with self.lock:
                    state['last_operator_event'] = copy.deepcopy(event)
                    self.gripper_states[arm] = state
                stop.wait(.03)
        except Exception as error:
            with self.lock:
                if event is not None and event.get('status') != 'completed':
                    event.update(status='failed', completion_confirmed=False,
                                 failed_monotonic_ns=time.monotonic_ns(), error=str(error))
                self.fault = error
            raise
        finally:
            with self.lock:
                if event is not None and event.get('status') in ('dispatching', 'awaiting_feedback'):
                    event.update(status='interrupted', completion_confirmed=False,
                                 interrupted_monotonic_ns=time.monotonic_ns())
            device.close()

    def _validate_gripper_feedback(self, state):
        raw = state.get('position_raw')
        position = state.get('position_normalized')
        if (type(raw) is not int or not 0 <= raw <= 1000
                or not isinstance(position, (int, float)) or isinstance(position, bool)
                or not np.isfinite(position) or not np.isclose(position, raw / 1000.)):
            raise RuntimeError('Invalid measured gripper position feedback')
        if type(state.get('initialized')) is not bool or type(state.get('moving')) is not bool:
            raise RuntimeError('Invalid gripper initialization/motion feedback')
        stamp = state.get('received_monotonic_ns')
        if type(stamp) is not int or not 0 < stamp <= time.monotonic_ns():
            raise RuntimeError('Invalid gripper feedback time')
        if (time.monotonic_ns() - stamp) / 1e6 > self.config['timing']['gripper_age_ms']:
            raise RuntimeError('Stale gripper feedback')

    def check(self):
        if self.closing.is_set():
            raise RuntimeError('Backend is closing/closed; create a new session')
        if self.fault is not None:
            raise RuntimeError('AR5 acquisition faulted') from self.fault
        for worker in self.workers:
            worker.check()
        if self.driver and hasattr(self.driver, 'check'):
            self.driver.check()

    def start(self, directory=None):
        self.check()
        if not self.prepared:
            raise RuntimeError('Prepare the backend before starting an episode')
        with self.lock:
            states = copy.deepcopy(self.gripper_states)
        if set(states) != set(ARMS):
            raise RuntimeError('Both gripper feedback streams must be ready')
        for state in states.values():
            self._validate_gripper_feedback(state)
        if self.gripper_busy or not all(s['initialized'] and not s['moving'] for s in states.values()):
            raise RuntimeError('Initialize grippers explicitly and wait until stationary before starting')
        self.driver.start()
        self.active = True

    def mouse(self):
        self.check()
        with self.lock:
            return copy.deepcopy(self.mouse_states)

    def observe(self):
        self.check()
        states = self.driver.observe()
        with self.lock:
            grippers = copy.deepcopy(self.gripper_states)
        # All copied proprioceptive feedback predates this decision cutoff.
        # Do not read the live gripper dictionary again after selecting it.
        stamp = time.monotonic_ns()
        history = self.buffer.snapshot(stamp)
        limits = self.config['timing']
        if set(states) != set(ARMS) or set(grippers) != set(ARMS):
            raise RuntimeError('Missing or unexpected arm/gripper feedback source')
        timing = dict(decision_monotonic_ns=stamp, timing_basis='host_receipt_monotonic',
                      exposure_synchronized=False, arms={}, cameras={}, grippers={})
        for arm in ARMS:
            self._validate_gripper_feedback(grippers[arm])
            if self.active and (not grippers[arm]['initialized'] or grippers[arm]['moving']
                                or grippers[arm].get('object_dropped')):
                raise RuntimeError(f'{arm} gripper changed during fixed-gripper episode')
            for kind, value, field, bound in (
                    ('arms', states[arm], 'received_monotonic_ns', 'state_age_ms'),
                    ('grippers', grippers[arm], 'received_monotonic_ns', 'gripper_age_ms')):
                age = (stamp-value[field])/1e6
                if not 0 <= age <= limits[bound]:
                    raise RuntimeError(f'{arm} {kind} stale/future feedback')
                timing[kind][arm] = dict(host_received_monotonic_ns=value[field], age_ms=age)
        arm_stamps = [s['received_monotonic_ns'] for s in states.values()]
        timing['arm_receipt_skew_ms'] = (max(arm_stamps)-min(arm_stamps))/1e6
        if timing['arm_receipt_skew_ms'] > limits['arm_skew_ms']:
            raise RuntimeError('Dual-arm feedback skew exceeds contract')
        obs = {'state': pack_state(states, grippers, self.config['world_T_base'])}
        raw, frames = {}, {}
        for name in CAMERAS:
            causal = [s for s in history.get(name, [])
                      if s.received_ns <= stamp and s.data.get('published_monotonic_ns', s.received_ns) <= stamp
                      and s.data.get('acquisition_timing', {}).get('ready_monotonic_ns', s.received_ns) <= stamp]
            if not causal:
                raise RuntimeError('Missing causal camera frame: ' + name)
            frame = frames[name] = causal[-1]
            age = (stamp-frame.received_ns)/1e6
            if age > limits['camera_age_ms']:
                raise RuntimeError('Stale camera frame: ' + name)
            identity = (frame.sequence, frame.received_ns)
            cached = self.frame_cache.get(name)
            if cached is None or cached[0] != identity:
                cached = (identity, crop_rgb(frame.data['rgb'], self.config.get('rois', {}).get(name)))
                self.frame_cache[name] = cached
            obs[name] = cached[1].copy()
            timing['cameras'][name] = dict(**frame.metadata(), age_ms=age,
                repeated=self.previous_frames.get(name) == identity,
                native_source=frame.data.get('native_source', frame.source),
                published_monotonic_ns=frame.data.get('published_monotonic_ns', frame.received_ns),
                alignment='latest causal receipt; no interpolation or exposure synchronization')
            if self.config.get('save_raw'):
                raw[name + '_rgb'] = frame.data['rgb'].copy()
                if 'depth_raw' in frame.data:
                    raw[name + '_depth_raw'] = frame.data['depth_raw'].copy()
        stamps = [f.received_ns for f in frames.values()]
        timing['camera_receipt_skew_ms'] = (max(stamps)-min(stamps))/1e6
        if timing['camera_receipt_skew_ms'] > limits['camera_skew_ms']:
            raise RuntimeError('Camera receipt skew exceeds contract')
        self.previous_frames = {name: (frame.sequence, frame.received_ns) for name, frame in frames.items()}
        return obs, dict(timing=timing, robot_raw=plain(states), grippers=plain(grippers),
                         camera_extra={name: plain({key: value for key, value in frame.data.items()
                             if not isinstance(value, np.ndarray)}) for name, frame in frames.items()},
                         wrench_available=False), raw

    def command(self, action, *, source='human', epoch=0):
        self.check()
        if not self.active:
            raise RuntimeError('Backend is stopped')
        return self.driver.command(action, source=source, epoch=epoch)

    def gripper(self, command, arm='left'):
        if not self.prepared or self.active or arm not in ARMS or command not in ('open', 'close', 'initialize'):
            raise RuntimeError('Grippers operate only outside a stopped fixed-gripper episode')
        self.check()
        with self.lock:
            if self.closing.is_set():
                raise RuntimeError('Backend is closing; gripper request rejected')
            if self.busy[arm]:
                raise RuntimeError('Gripper operation still pending')
            state = self.gripper_states.get(arm)
            if state is None:
                raise RuntimeError('No gripper feedback yet')
            self._require_gripper_command(state, command)
            self.busy[arm] = True
            self.gripper_sequence += 1
            event = dict(id=self.gripper_sequence, arm=arm, request=command, status='queued',
                         requested_monotonic_ns=time.monotonic_ns(), completion_confirmed=False)
            self._gripper_events.append(event)
            try:
                self.gripper_requests[arm].put_nowait(event)
            except Exception:
                self.busy[arm] = False
                event.update(status='rejected', error='request_queue_full')
                raise
            return event['id']

    def _require_gripper_command(self, state, command):
        """Validate at request time and again against feedback before dispatch."""
        self._validate_gripper_feedback(state)
        if state['moving'] or state.get('initialization_state') == 2:
            raise RuntimeError('Wait for existing gripper motion/initialization')
        if command == 'initialize' and state['initialized']:
            raise RuntimeError('Gripper already initialized; rehoming is a separate setup operation')
        if command != 'initialize' and not state['initialized']:
            raise RuntimeError('Initialize the gripper before opening or closing')

    def stop(self):
        try:
            if self.driver:
                self.driver.stop()
            self.active = False
        except Exception as error:
            self.fault = error
            raise

    def close(self):
        # Publish stop intent before any lock, driver close or worker join can
        # block. An already claimed dispatch may finish; it cannot be retried
        # or described as physically stopped by closing the serial connection.
        self.closing.set()
        for worker in self.workers:
            stop = getattr(worker, 'stop', None)
            if stop is not None:
                stop.set()
        with self.lock:
            for event in self._gripper_events:
                if event['status'] == 'queued':
                    event.update(status='cancelled', cancelled_monotonic_ns=time.monotonic_ns())
            for requests in self.gripper_requests.values():
                while True:
                    try:
                        requests.get_nowait()
                    except Empty:
                        break
        errors = []
        if self.driver:
            try:
                self.driver.close()
            except Exception as error:
                errors.append(error)
        for worker in self.workers:
            try:
                worker.close()
            except Exception as error:
                errors.append(error)
        self.workers.clear()
        self.prepared = self.active = False
        if errors:
            raise RuntimeError('Backend cleanup incomplete') from errors[0]
