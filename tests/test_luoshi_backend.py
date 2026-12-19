"""Live-backend composition with injected cameras/HID/arms/grippers only."""

import copy
import json
from pathlib import Path
import tempfile
from threading import Event, Thread
import time
import unittest
from unittest.mock import patch

import numpy as np

from luoshi_env.backend import AR5Backend, _CameraSink
from luoshi_env.contract import ARMS, CAMERAS
from tabletop_pick.cameras import crop_rgb
from usb_insertion.mouse import MouseSample
from usb_insertion.sources import Worker
from usb_insertion.timing import Sample, SensorBuffer, TimingError

ROOT = Path(__file__).resolve().parents[1]


def config():
    c = json.loads((ROOT/'configs/luoshi_dual_hil/synthetic.json').read_text())
    c.update(backend='ar5', calibration_status='reviewed', calibration_id='test-only',
             hardware_review_reference='injected-test-only')
    c['driver'].update(reviewed=True, sdk_sha256='0' * 64)
    for i, name in enumerate(CAMERAS):
        c['cameras'][name] = dict(driver='realsense', serial=f'fake-{i}')
    for arm in ARMS:
        c['grippers'][arm].update(protocol_verified=True, verification_reference='test-only',
                                  operation_timeout_s=.3, completion_settle_s=.02)
        c['grippers'][arm]['transport'].pop('port_env')
        c['grippers'][arm]['transport']['port'] = '/dev/no-real-' + arm
    return c


def gripper_state(**overrides):
    result = dict(initialized=True, initialization_state=1, moving=False, grip_state=1,
                  is_grasped=False, object_dropped=False, position_raw=500,
                  position_normalized=.5, position_valid=True, target_position_raw=500,
                  received_monotonic_ns=time.monotonic_ns(), width_m=None, width_valid=False)
    result.update(overrides)
    return result


class FakeDriver:
    def __init__(self):
        self.calls = []
        self.states = {}
        self.fresh = True
        self.fail_prepare = False
        self.fail_close = False
        self.fail_stop = False
        for arm in ARMS:
            pose = np.eye(4)
            pose[:3, 3] = [.4, 0., .3]
            self.states[arm] = dict(q=np.zeros(7), dq=np.zeros(7), tcp_pose=pose,
                                   reference_pose=pose.copy(), joint_reference=np.zeros(7),
                                   reference_velocity=np.zeros(7), received_monotonic_ns=time.monotonic_ns())

    def prepare(self):
        self.calls.append('prepare')
        if self.fail_prepare:
            raise RuntimeError('primary preparation failure')

    def start(self):
        self.calls.append('start')

    def check(self):
        pass

    def observe(self):
        if self.fresh:
            for state in self.states.values():
                state['received_monotonic_ns'] = time.monotonic_ns()
        return copy.deepcopy(self.states)

    def stop(self):
        self.calls.append('stop')
        if self.fail_stop:
            raise RuntimeError('stop not confirmed')

    def close(self):
        self.calls.append('close')
        if self.fail_close:
            raise RuntimeError('cleanup failure')


class FakeGripper:
    def __init__(self, mode='normal', initialized=True):
        self.mode = mode
        self.current = gripper_state(initialized=initialized, initialization_state=int(initialized))
        self.calls = []
        self.frames = []
        self.closed = False

    def connect(self):
        self.calls.append('connect')
        return self.read_state()

    def read_state(self):
        if self.frames:
            self.current.update(self.frames.pop(0))
        self.current['received_monotonic_ns'] = time.monotonic_ns()
        self.current['position_normalized'] = self.current['position_raw'] / 1000.
        return copy.deepcopy(self.current)

    def command(self, request):
        self.calls.append(request)
        target = 1000 if request == 'open' else 0
        self.current['target_position_raw'] = target
        if self.mode == 'normal':
            self.frames = [{}, {}, dict(moving=True, grip_state=0),
                           dict(moving=False, grip_state=1, position_raw=target)]
        elif self.mode == 'drop':
            self.frames = [dict(object_dropped=True, grip_state=3)]
        return dict(register_acknowledged=True, completion_confirmed=False,
                    acknowledged_monotonic_ns=time.monotonic_ns())

    def initialize(self):
        self.calls.append('initialize')
        self.frames = [{}, dict(initialization_state=2, moving=True),
                       dict(initialization_state=1, initialized=True, moving=False)]
        return dict(register_acknowledged=True, completion_confirmed=False,
                    acknowledged_monotonic_ns=time.monotonic_ns())

    def close(self):
        self.closed = True


class NullMouse:
    def poll(self):
        stamp = time.monotonic_ns()
        return MouseSample(np.zeros(6), (0, 0), stamp, stamp)

    def close(self):
        pass


class FakeCameraWorker:
    def __init__(self):
        self.closed = False

    def check(self):
        pass

    def close(self):
        self.closed = True


class BackendTests(unittest.TestCase):
    def backend(self):
        driver = FakeDriver()
        backend = AR5Backend(config(), driver=driver)
        backend.gripper_states = {arm: gripper_state() for arm in ARMS}
        return backend, driver

    def cameras(self, backend, *, stamp=None, sequence=0, offsets=None):
        stamp = stamp or time.monotonic_ns()
        for i, name in enumerate(CAMERAS):
            received = stamp + (offsets or {}).get(name, 0)
            backend.buffer.append(Sample(name, sequence, received, float(sequence + 1), 'test-clock',
                dict(rgb=np.full((16, 16, 3), 30 + i, np.uint8),
                     depth_raw=np.ones((16, 16), np.uint16), depth_scale_m=.001)))

    def test_camera_source_remapping_and_duplicate_frame_rejection(self):
        buffer = SensorBuffer()
        sink = _CameraSink(buffer, 'scene')
        stamp = time.monotonic_ns()
        sample = Sample('side_policy', 1, stamp, 1., 'zed_image_ns',
                        dict(rgb=np.zeros((2, 2, 3), np.uint8)))
        sink.append(sample)
        frame = buffer.snapshot(time.monotonic_ns())['scene'][0]
        self.assertEqual(frame.source, 'scene')
        self.assertEqual(frame.data['native_source'], 'side_policy')
        self.assertEqual(sample.source, 'side_policy')
        with self.assertRaises(TimingError):
            sink.append(sample)

    def test_repeated_camera_uses_cache_and_raw_returns_independent_arrays(self):
        backend, driver = self.backend()
        backend.config['save_raw'] = True
        self.cameras(backend)
        with patch('luoshi_env.backend.crop_rgb', wraps=crop_rgb) as crop:
            obs, meta, raw = backend.observe()
            self.assertEqual(crop.call_count, 3)
            self.assertFalse(any(c['repeated'] for c in meta['timing']['cameras'].values()))
            obs['left_wrist'][:] = 0
            raw['left_wrist_rgb'][:] = 0
            obs2, meta2, raw2 = backend.observe()
            self.assertEqual(crop.call_count, 3)
            self.assertTrue(all(c['repeated'] for c in meta2['timing']['cameras'].values()))
            self.assertTrue(np.all(obs2['left_wrist'] == 30))
            self.assertTrue(np.all(raw2['left_wrist_rgb'] == 30))
            self.assertEqual(meta2['camera_extra']['left_wrist']['depth_scale_m'], .001)

    def test_future_or_not_yet_processed_frame_is_not_selected(self):
        backend, driver = self.backend()
        stamp = time.monotonic_ns()
        self.cameras(backend, stamp=stamp)
        for sequence, data in [(1, dict(published_monotonic_ns=stamp + 10**10)),
                               (2, dict(acquisition_timing={'ready_monotonic_ns': stamp + 10**10}))]:
            backend.buffer.append(Sample('scene', sequence, stamp + sequence,
                float(sequence + 1), 'test-clock', dict(rgb=np.zeros((16, 16, 3), np.uint8), **data)))
        _, meta, _ = backend.observe()
        self.assertEqual(meta['timing']['cameras']['scene']['sequence'], 0)

    def test_stale_camera_rejected_without_mutating_observation_history(self):
        backend, driver = self.backend()
        self.cameras(backend, stamp=time.monotonic_ns() - 200_000_000)
        with self.assertRaisesRegex(RuntimeError, 'Stale camera'):
            backend.observe()
        self.assertEqual(backend.previous_frames, {})

    def test_camera_skew_rejected_before_repeated_ids_advance(self):
        backend, driver = self.backend()
        self.cameras(backend, stamp=time.monotonic_ns() - 80_000_000,
                     offsets={'scene': 75_000_000})
        with self.assertRaisesRegex(RuntimeError, 'Camera receipt skew'):
            backend.observe()
        self.assertEqual(backend.previous_frames, {})

    def test_arm_age_future_and_skew_checked_independently(self):
        for offset, phrase in [(-100_000_000, 'stale/future'), (100_000_000, 'stale/future'),
                               (-40_000_000, 'feedback skew')]:
            with self.subTest(offset=offset):
                backend, driver = self.backend()
                driver.fresh = False
                now = time.monotonic_ns()
                for state in driver.states.values():
                    state['received_monotonic_ns'] = now
                driver.states['left']['received_monotonic_ns'] += offset
                self.cameras(backend)
                with self.assertRaisesRegex(RuntimeError, phrase):
                    backend.observe()

    def test_stale_gripper_feedback_does_not_start_arm_driver(self):
        backend, driver = self.backend()
        backend.prepared = True
        backend.gripper_states['left']['received_monotonic_ns'] -= 10**9
        with self.assertRaisesRegex(RuntimeError, 'Stale gripper'):
            backend.start()
        self.assertNotIn('start', driver.calls)

    def test_shared_serial_bus_and_symlink_alias_rejected_before_prepare(self):
        backend, driver = self.backend()
        with tempfile.TemporaryDirectory() as directory:
            endpoint = Path(directory)/'serial'
            endpoint.touch()
            alias = Path(directory)/'alias'
            alias.symlink_to(endpoint)
            for arm, path in zip(ARMS, [endpoint, alias]):
                backend.config['grippers'][arm]['transport']['port'] = str(path)
            backend.config['grippers']['right']['transport']['slave_id'] = 2
            with self.assertRaisesRegex(ValueError, 'shared-owner'):
                backend.prepare()
        self.assertEqual(driver.calls, [])

    def test_primary_prepare_error_preserved_if_cleanup_also_fails(self):
        backend, driver = self.backend()
        driver.fail_prepare = driver.fail_close = True
        with self.assertRaisesRegex(RuntimeError, 'primary preparation failure') as raised:
            backend.prepare()
        self.assertIn('cleanup', str(raised.exception.__cause__))
        self.assertFalse(backend.prepared)

    def test_stop_failure_latches_and_blocks_gripper_commands(self):
        backend, driver = self.backend()
        backend.active = backend.prepared = True
        driver.fail_stop = True
        with self.assertRaisesRegex(RuntimeError, 'stop not confirmed'):
            backend.stop()
        self.assertTrue(backend.active)
        with self.assertRaises(RuntimeError):
            backend.gripper('open')

    def test_prepare_grippers_is_read_only_and_partial_camera_failure_cleans_up(self):
        driver = FakeDriver()
        devices = []
        cameras = []
        def gripper_factory(c):
            result = FakeGripper(initialized=False)
            devices.append(result)
            return result
        def camera_factory(sink, name, camera):
            stamp = time.monotonic_ns()
            sink.append(Sample('hardware-source', 0, stamp, 1., 'fake',
                               dict(rgb=np.zeros((16, 16, 3), np.uint8))))
            result = FakeCameraWorker()
            cameras.append(result)
            return result
        backend = AR5Backend(config(), driver=driver, gripper_factory=gripper_factory,
                             camera_factory=camera_factory, mouse_factory=lambda path: NullMouse())
        try:
            backend.prepare()
            self.assertEqual([d.calls for d in devices], [['connect'], ['connect']])
            self.assertTrue(all(not s['position_valid'] for s in backend.gripper_states.values()))
            with self.assertRaisesRegex(RuntimeError, 'Initialize'):
                backend.start()
        finally:
            backend.close()
        self.assertTrue(all(d.closed for d in devices))
        self.assertTrue(all(c.closed for c in cameras))
        driver = FakeDriver()
        cameras.clear()
        def failure_factory(sink, name, camera):
            if name == 'right_wrist':
                raise RuntimeError('camera start failure')
            return camera_factory(sink, name, camera)
        backend = AR5Backend(config(), driver=driver, camera_factory=failure_factory)
        with self.assertRaisesRegex(RuntimeError, 'camera start failure'):
            backend.prepare()
        self.assertTrue(cameras[0].closed)
        self.assertEqual(driver.calls, ['prepare', 'close'])

    def gripper_backend(self, device):
        backend, driver = self.backend()
        backend.prepared = True
        backend.gripper_factory = lambda config: device
        backend.gripper_states['left'] = device.read_state()
        worker = Worker(lambda stop: backend._gripper_loop('left', stop), 'fake-ag')
        backend.workers.append(worker)
        return backend, driver

    def wait_for(self, predicate, timeout=1.):
        deadline = time.monotonic() + timeout
        while not predicate():
            if time.monotonic() > deadline:
                self.fail('Timed out waiting for injected worker')
            time.sleep(.005)

    def test_register_ack_does_not_clear_busy_until_actual_motion_and_settle(self):
        device = FakeGripper()
        backend, driver = self.gripper_backend(device)
        try:
            request = backend.gripper('close')
            self.wait_for(lambda: bool(backend.gripper_events[0].get('response')))
            self.assertTrue(backend.gripper_busy)
            self.assertFalse(backend.gripper_events[0]['completion_confirmed'])
            with self.assertRaisesRegex(RuntimeError, 'pending'):
                backend.gripper('open')
            self.wait_for(lambda: not backend.gripper_busy)
            event = backend.gripper_events[0]
            self.assertEqual(event['id'], request)
            self.assertTrue(event['completion_confirmed'])
            self.assertTrue(event['observed_start'])
            self.assertEqual(event['after']['position_raw'], 0)
            self.assertGreater(event['completed_monotonic_ns'], event['acknowledged_monotonic_ns'])
        finally:
            backend.close()

    def test_stationary_old_state_after_ack_times_out_and_blocks_start(self):
        backend, driver = self.gripper_backend(FakeGripper(mode='never-moves'))
        try:
            backend.gripper('close')
            self.wait_for(lambda: backend.fault is not None)
            self.assertTrue(backend.gripper_busy)
            self.assertEqual(backend.gripper_events[0]['status'], 'failed')
            with self.assertRaisesRegex(RuntimeError, 'faulted'):
                backend.start()
            self.assertNotIn('start', driver.calls)
        finally:
            backend.close()

    def test_explicit_initialization_requires_fresh_transition_and_no_automatic_repeat(self):
        device = FakeGripper(initialized=False)
        backend, driver = self.gripper_backend(device)
        try:
            self.assertNotIn('initialize', device.calls)
            backend.gripper('initialize')
            self.wait_for(lambda: not backend.gripper_busy)
            self.assertEqual(device.calls.count('initialize'), 1)
            self.assertTrue(backend.gripper_states['left']['position_valid'])
            with self.assertRaisesRegex(RuntimeError, 'already initialized'):
                backend.gripper('initialize')
            self.assertEqual(device.calls.count('initialize'), 1)
        finally:
            backend.close()

    def test_object_drop_is_failed_operation_not_completed_grasp(self):
        backend, driver = self.gripper_backend(FakeGripper(mode='drop'))
        try:
            backend.gripper('close')
            self.wait_for(lambda: backend.fault is not None)
            self.assertFalse(backend.gripper_events[0]['completion_confirmed'])
            self.assertIn('dropped', backend.gripper_events[0]['error'])
        finally:
            backend.close()

    def test_initialize_rejects_existing_motion_at_request_and_dispatch(self):
        backend, _ = self.backend()
        backend.prepared = True
        backend.gripper_states['left'] = gripper_state(
            initialized=False, initialization_state=2, moving=True, grip_state=0)
        with self.assertRaisesRegex(RuntimeError, 'existing gripper motion'):
            backend.gripper('initialize')
        self.assertFalse(backend.gripper_events)

        # The public snapshot was stationary, but fresh device feedback changed
        # before the request reached the worker. Revalidate before any write.
        backend.gripper_states['left'] = gripper_state(initialized=False, initialization_state=0)
        backend.gripper('initialize')
        device = FakeGripper(initialized=False)
        device.current.update(initialization_state=2, moving=True, grip_state=0)
        backend.gripper_factory = lambda config: device
        worker = Worker(lambda stop: backend._gripper_loop('left', stop), 'fake-initializing-ag')
        backend.workers.append(worker)
        try:
            self.wait_for(lambda: backend.fault is not None)
            self.assertNotIn('initialize', device.calls)
            self.assertEqual(backend.gripper_events[0]['status'], 'failed')
        finally:
            backend.close()

    def test_close_cancels_dequeued_request_before_dispatch_and_signals_all_workers(self):
        reading, release = Event(), Event()
        backend, driver = self.backend()
        backend.prepared = True

        class DelayedRead(FakeGripper):
            reads = 0

            def read_state(self):
                self.reads += 1
                if self.reads == 2:  # connect is read one; pre-dispatch is read two.
                    reading.set()
                    if not release.wait(1):
                        raise RuntimeError('test did not release feedback')
                return super().read_state()

        device = DelayedRead()
        backend.gripper_factory = lambda config: device
        backend.gripper('open')
        worker = Worker(lambda stop: backend._gripper_loop('left', stop), 'fake-delayed-ag')
        backend.workers.append(worker)
        camera = FakeCameraWorker()
        camera.stop = Event()
        backend.workers.insert(0, camera)
        self.assertTrue(reading.wait(1))
        closed = driver.close

        def close_driver():
            self.assertTrue(backend.closing.is_set())
            self.assertTrue(worker.stop.is_set())
            self.assertTrue(camera.stop.is_set())
            self.assertEqual(backend.gripper_events[0]['status'], 'cancelled')
            release.set()
            closed()

        driver.close = close_driver
        try:
            backend.close()
        finally:
            release.set()
            worker.close()
        self.assertEqual(device.calls, ['connect'])
        self.assertTrue(device.closed)
        self.assertEqual(backend.gripper_events[0]['status'], 'cancelled')

    def test_close_stop_intent_is_not_blocked_by_inflight_serial_command(self):
        dispatched, release = Event(), Event()

        class DelayedCommand(FakeGripper):
            def command(self, request):
                dispatched.set()
                if not release.wait(1):
                    raise RuntimeError('test did not release command')
                return super().command(request)

        device = DelayedCommand()
        backend, _ = self.gripper_backend(device)
        backend.gripper('open')
        self.assertTrue(dispatched.wait(1))
        worker = backend.workers[0]
        errors = []

        def close_backend():
            try:
                backend.close()
            except Exception as error:
                errors.append(error)

        closer = Thread(target=close_backend)
        closer.start()
        try:
            self.assertTrue(backend.closing.wait(.3))
            self.assertTrue(worker.stop.wait(.3))
            with self.assertRaisesRegex(RuntimeError, 'closing'):
                backend.gripper('close')
        finally:
            release.set()
            closer.join(2)
        self.assertFalse(closer.is_alive())
        self.assertFalse(errors)
        self.assertEqual(device.calls, ['connect', 'open'])
        self.assertEqual(backend.gripper_events[0]['status'], 'interrupted')
        self.assertTrue(device.closed)

    def test_gripper_publication_after_snapshot_is_deferred_to_next_observation(self):
        backend, _ = self.backend()
        self.cameras(backend)
        selected = backend.gripper_states['left']['received_monotonic_ns']
        snapshot = backend.buffer.snapshot

        def publish_during_snapshot(cutoff):
            with backend.lock:
                backend.gripper_states['left']['received_monotonic_ns'] = time.monotonic_ns()
            return snapshot(cutoff)

        backend.buffer.snapshot = publish_during_snapshot
        _, metadata, _ = backend.observe()
        self.assertEqual(metadata['timing']['grippers']['left']['host_received_monotonic_ns'], selected)
        self.assertGreater(backend.gripper_states['left']['received_monotonic_ns'],
                           metadata['timing']['decision_monotonic_ns'])
        # A timestamp already in the future when copied is still rejected.
        backend.gripper_states['left']['received_monotonic_ns'] = time.monotonic_ns() + 1_000_000_000
        with self.assertRaisesRegex(RuntimeError, 'feedback time'):
            backend.observe()


if __name__ == '__main__':
    unittest.main()
