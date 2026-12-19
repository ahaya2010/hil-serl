"""No devices: dual process faults, epoch boundaries and bounded target checks."""

import multiprocessing as mp
import queue
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from scipy.spatial.transform import Rotation

from luoshi_env.arm_driver import (DualArmDriver, EndpointLocks, joint_reference_step, target_pose,
                                    validate_driver_config, validate_local_kinematics, _arm_worker)


def driver_config():
    arms = {}
    for index, name in enumerate(('left', 'right')):
        world = np.eye(4)
        world[1, 3] = index * 1.
        arms[name] = dict(host_env='TEST_' + name.upper(), expected_model='fake-7',
                         flange_T_tcp=np.eye(4).tolist(), world_T_base=world.tolist(),
                         workspace_low=[-.5, -.5, -.5], workspace_high=[.5, .5, .5])
    return dict(arms=arms, action_scale=[.001]*3+[.01]*3, servo_hz=50,
                max_lateness_s=.1, dispatch_timeout_s=.4, command_timeout_s=1.,
                feedback_timeout_s=.2, startup_timeout_s=10, shutdown_timeout_s=2.,
                max_state_skew_s=.1)


class FakeArm:
    simulated = True

    def __init__(self, name, config):
        self.name, self.config = name, config
        self.q = np.zeros(7)
        self.dq = np.zeros(7)
        self.enabled = False
        self.sends = 0

    def prepare(self):
        if self.config.get('fail_prepare') == self.name:
            raise RuntimeError('Injected preparation error')
        return self.observe()

    def start(self):
        if self.config.get('fail_start') == self.name:
            raise RuntimeError('Injected start error')
        if self.config.get('slow_start') == self.name:
            time.sleep(.25)
        self.enabled = True

    def begin(self):
        pass

    def observe(self):
        tcp = np.eye(4)
        tcp[:3, 3] = self.q[:3]
        tcp[:3, :3] = Rotation.from_rotvec(self.q[3:6]).as_matrix()
        stamp = time.monotonic_ns()
        if self.config.get('stale_arm') == self.name and self.sends > 1:
            stamp -= 10**9
        return dict(q=self.q.copy(), dq=self.dq.copy(), tcp_pose=tcp,
                    received_monotonic_ns=stamp, joint_limits=np.tile([-2., 2.], (7, 1)),
                    simulated=True)

    def inverse(self, pose, seed):
        q = np.zeros(7)
        q[:3] = pose[:3, 3]
        q[3:6] = Rotation.from_matrix(pose[:3, :3]).as_rotvec()
        return q

    def forward_tcp(self, q):
        pose = np.eye(4)
        pose[:3, 3] = q[:3]
        pose[:3, :3] = Rotation.from_rotvec(q[3:6]).as_matrix()
        if self.config.get('unsafe_intermediate') == self.name and q[0] > 0:
            pose[0, 3] += 1.
        return pose

    def send(self, q):
        if not self.enabled:
            raise RuntimeError('send before start')
        self.sends += 1
        if self.config.get('fail_send') == self.name and self.sends > 2:
            raise RuntimeError('Injected send error')
        if self.config.get('slow_send') == self.name and self.sends > 2:
            time.sleep(.2)
        self.q = q.copy()

    def stop(self):
        if self.config.get('fail_stop') == self.name:
            raise RuntimeError('Injected unconfirmed stop')
        self.enabled = False

    def close(self):
        self.stop()


class DriverMathTests(unittest.TestCase):
    def setUp(self):
        self.config = validate_driver_config(driver_config())
        self.arm = self.config['arms']['left']

    def test_config_requires_both_arms_transforms_and_explicit_scale(self):
        for key in ('arms', 'action_scale'):
            c = driver_config()
            del c[key]
            with self.assertRaises((ValueError, KeyError)):
                validate_driver_config(c)
        c = driver_config()
        c['arms']['left']['flange_T_tcp'][0][0] = -1
        with self.assertRaises(ValueError):
            validate_driver_config(c)

    def test_live_config_is_pure_and_requires_exact_sdk_model_and_env_names(self):
        c = driver_config()
        c.update(reviewed=True, sdk_sha256='a'*64)
        with mock.patch('luoshi_env.arm_driver.verify_sdk', side_effect=AssertionError('No SDK import')):
            validate_driver_config(c, live=True)
        for key, value in [('reviewed', False), ('sdk_sha256', 'X'*64),
                           ('local_host_env', 'bad-env')]:
            invalid = dict(c, **{key: value})
            with self.assertRaises(ValueError):
                validate_driver_config(invalid, live=True)
        c['arms']['left'].pop('expected_model')
        with self.assertRaisesRegex(ValueError, 'expected_model'):
            validate_driver_config(c, live=True)

    def test_fixed_joint_goals_converge_without_overshoot_and_obey_acceleration(self):
        period, speed, acceleration = .02, .15, .5
        for goal in (.00001, .001, .00317, .029, -.017):
            target, position, velocity = np.full(7, goal), np.zeros(7), np.zeros(7)
            for _ in range(300):
                updated, next_velocity = joint_reference_step(position, velocity, target, period, speed, acceleration)
                self.assertLessEqual(np.max(np.abs(next_velocity)), speed + 1e-12)
                self.assertLessEqual(np.max(np.abs(next_velocity - velocity)), acceleration*period + 1e-12)
                self.assertTrue(np.all(updated >= min(0., goal)-1e-12))
                self.assertTrue(np.all(updated <= max(0., goal)+1e-12))
                position, velocity = updated, next_velocity
            np.testing.assert_allclose(position, target, atol=1e-12)
            np.testing.assert_allclose(velocity, 0, atol=1e-12)

    def test_changed_joint_goal_brakes_without_fabricating_instant_zero_velocity(self):
        position, velocity, target = np.zeros(7), np.full(7, .15), np.zeros(7)
        updated, velocity = joint_reference_step(position, velocity, target, .02, .15, .5)
        self.assertTrue(np.all(updated > position))
        np.testing.assert_allclose(velocity, .14)
        position = updated
        for _ in range(300):
            position, velocity = joint_reference_step(position, velocity, target, .02, .15, .5)
        np.testing.assert_allclose(position, target, atol=1e-12)
        np.testing.assert_allclose(velocity, 0, atol=1e-12)

    def test_zero_and_new_epoch_cancel_old_reference(self):
        measured, reference = np.eye(4), np.eye(4)
        reference[0, 3] = .008
        stopped = target_pose(reference, measured, np.zeros(6), self.arm, self.config)
        np.testing.assert_equal(stopped, measured)
        action = np.array([1., 0, 0, 0, 0, 0])
        new = target_pose(reference, measured, action, self.arm, self.config, reset_reference=True)
        self.assertAlmostEqual(new[0, 3], .001)

    def test_rotation_is_base_frame_and_keeps_tcp_translation(self):
        measured = np.eye(4)
        measured[:3, :3] = Rotation.from_euler('z', np.pi/2).as_matrix()
        result = target_pose(measured, measured, [0, 0, 0, 1, 0, 0], self.arm, self.config)
        np.testing.assert_allclose(result[:3, :3], Rotation.from_rotvec([.01, 0, 0]).as_matrix() @ measured[:3, :3])
        np.testing.assert_equal(result[:3, 3], measured[:3, 3])

    def test_out_of_range_workspace_and_tracking_rejected(self):
        with self.assertRaises(ValueError):
            target_pose(np.eye(4), np.eye(4), [2., 0, 0, 0, 0, 0], self.arm, self.config)
        measured = np.eye(4)
        measured[0, 3] = .5
        with self.assertRaisesRegex(RuntimeError, 'workspace'):
            target_pose(measured, measured, [1., 0, 0, 0, 0, 0], self.arm, self.config)
        reference = np.eye(4)
        reference[0, 3] = .02
        with self.assertRaisesRegex(RuntimeError, 'tracking'):
            target_pose(reference, np.eye(4), [1., 0, 0, 0, 0, 0], self.arm, self.config)

    def test_endpoint_lock_prevents_another_owner_and_releases(self):
        hosts = ['test-driver-exclusive-left', 'test-driver-exclusive-right']
        first = EndpointLocks(hosts)
        try:
            with self.assertRaisesRegex(RuntimeError, 'already owned'):
                EndpointLocks(hosts)
        finally:
            first.close()
        other = EndpointLocks(hosts)
        other.close()

    def test_local_model_checks_measured_pose_and_jacobian_convention(self):
        def fk(q):
            pose = np.eye(4)
            pose[:3, 3] = q[:3]
            return pose
        jac = np.zeros((6, 7))
        jac[:3, :3] = np.eye(3)
        validate_local_kinematics(fk, lambda q: jac, np.zeros(7), np.eye(4))
        with self.assertRaisesRegex(RuntimeError, 'Jacobian'):
            validate_local_kinematics(fk, lambda q: -jac, np.zeros(7), np.eye(4))
        measured = np.eye(4)
        measured[0, 3] = .1
        with self.assertRaisesRegex(RuntimeError, 'FK'):
            validate_local_kinematics(fk, lambda q: jac, np.zeros(7), measured)

    def test_real_prepare_requires_explicit_execution_before_sdk_import(self):
        driver = DualArmDriver(driver_config())
        with self.assertRaisesRegex(ValueError, 'execute=True'):
            driver.prepare()
        self.assertFalse(driver.processes)


class DriverProcessTests(unittest.TestCase):
    def make_driver(self, **changes):
        config = driver_config()
        config.update(changes)
        driver = DualArmDriver(config, adapter_factory=FakeArm)
        self.addCleanup(driver.close)
        driver.prepare()
        return driver

    def test_prepare_is_inactive_then_command_has_real_dispatch_timestamps(self):
        driver = self.make_driver()
        self.assertFalse(driver.active)
        with self.assertRaises(RuntimeError):
            driver.observe()
        driver.start()
        action = np.zeros(12)
        action[0], action[7] = .5, -.5
        command = driver.command(action, source='policy', epoch=1)
        receipt = command['arms']
        self.assertTrue(command['accepted'])
        self.assertEqual(command['accepted_sequence'], command['sequence'])
        np.testing.assert_equal(command['action'], action)
        for name in ('left', 'right'):
            item = receipt[name]
            self.assertLessEqual(item['requested_monotonic_ns'], item['sent_monotonic_ns'])
            self.assertLessEqual(item['sent_monotonic_ns'], item['dispatched_monotonic_ns'])
            self.assertTrue(item['dispatched_to_sdk'])
            self.assertFalse(item['controller_acknowledged'])
            self.assertFalse(item['sent_to_robot'])
        held = driver.hold(epoch=2)['arms']
        self.assertEqual(held['left']['source'], 'hold')
        np.testing.assert_equal(held['left']['action'], np.zeros(6))
        state = driver.observe()
        self.assertIn('reference_pose', state['left'])
        for name in ('left', 'right'):
            self.assertGreaterEqual(state[name]['received_monotonic_ns'], held[name]['dispatched_monotonic_ns'])
            self.assertEqual(state[name]['active_sequence'], held[name]['sequence'])
        driver.stop()
        self.assertTrue(all(r['confirmed'] for r in driver.messages['closed'].values()))

    def test_source_change_without_epoch_stops_both(self):
        driver = self.make_driver()
        driver.start()
        driver.command(np.zeros(12), source='human', epoch=0)
        with self.assertRaisesRegex(RuntimeError, 'epoch'):
            driver.command(np.zeros(12), source='policy', epoch=0)
        driver.stop()
        self.assertFalse(any(p.is_alive() for p in driver.processes.values()))

    def test_start_waits_for_fresh_observation_after_unequal_arm_setup_times(self):
        driver = self.make_driver(slow_start='right')
        driver.start()
        driver.command(np.zeros(12), source='human', epoch=0)
        driver.observe()

    def test_repeated_episodes_reprepare_without_resetting_robot_or_epoch_requirement(self):
        driver = self.make_driver()
        for _ in range(2):
            driver.start()
            result = driver.command(np.zeros(12), source='human', epoch=0)
            self.assertEqual(result['control_epoch'], 0)
            driver.stop()

    def test_input_watchdog_stops_without_another_parent_call(self):
        driver = self.make_driver(command_timeout_s=.3, dispatch_timeout_s=.15)
        driver.start()
        time.sleep(.5)
        with self.assertRaises(RuntimeError):
            driver.observe()
        driver.stop()
        self.assertTrue(driver.stopping.is_set())

    def test_one_arm_send_error_stops_both_and_no_receipt_is_fabricated(self):
        driver = self.make_driver(fail_send='right')
        driver.start()
        time.sleep(.08)
        with self.assertRaises(RuntimeError):
            driver.command(np.zeros(12), source='human', epoch=1)
        driver.stop()
        self.assertFalse(any(p.is_alive() for p in driver.processes.values()))

    def test_stale_feedback_triggers_shared_stop(self):
        driver = self.make_driver(stale_arm='right')
        driver.start()
        time.sleep(.08)
        with self.assertRaises(RuntimeError):
            driver.observe()
        driver.stop()

    def test_smoothed_joint_target_is_checked_in_tcp_workspace_before_send(self):
        driver = self.make_driver(unsafe_intermediate='left')
        driver.start()
        action = np.zeros(12)
        action[0] = 1.
        with self.assertRaisesRegex(RuntimeError, 'workspace'):
            driver.command(action, source='human', epoch=0)
        driver.stop()

    def test_prepare_error_closes_other_worker_without_starting(self):
        driver = DualArmDriver(dict(driver_config(), fail_prepare='right'), adapter_factory=FakeArm)
        with self.assertRaisesRegex(RuntimeError, 'preparation'):
            driver.prepare()
        self.assertFalse(driver.processes)

    def test_one_arm_start_error_stops_and_joins_both_workers(self):
        driver = self.make_driver(fail_start='right')
        with self.assertRaisesRegex(RuntimeError, 'start error'):
            driver.start()
        self.assertFalse(driver.active)
        self.assertFalse(any(p.is_alive() for p in driver.processes.values()))
        self.assertTrue(all(v['confirmed'] for v in driver.messages['closed'].values()))

    def test_unconfirmed_stop_remains_interlocked_after_repeated_close(self):
        with tempfile.TemporaryDirectory() as directory, mock.patch('luoshi_env.arm_driver.tempfile.gettempdir', return_value=directory):
            config = dict(driver_config(), fail_stop='right')
            driver = DualArmDriver(config, adapter_factory=FakeArm)
            driver.prepare()
            locks = EndpointLocks(['test-unconfirmed-left', 'test-unconfirmed-right'])
            driver.endpoint_locks = locks
            driver.start()
            try:
                for _ in range(2):
                    with self.assertRaisesRegex(RuntimeError, 'not confirmed'):
                        driver.close()
                    self.assertIs(driver.endpoint_locks, locks)
                    self.assertTrue(driver.stop_unconfirmed)
                with self.assertRaisesRegex(RuntimeError, 'unconfirmed'):
                    driver.prepare()
                locks.close()  # Simulate process exit: persistent interlock must still refuse reuse.
                with self.assertRaisesRegex(RuntimeError, 'unconfirmed'):
                    EndpointLocks(['test-unconfirmed-left', 'test-unconfirmed-right'])
                self.assertEqual(len(list(Path(directory).rglob('*.unconfirmed'))), 2)
            finally:
                locks.close()

    def test_tcp_separation_rejects_colliding_configuration(self):
        config = driver_config()
        config['arms']['right']['world_T_base'] = np.eye(4).tolist()
        driver = DualArmDriver(config, adapter_factory=FakeArm)
        with self.assertRaisesRegex(RuntimeError, 'separation'):
            driver.prepare()
        self.assertFalse(driver.processes)


class WorkerSendBoundaryTests(unittest.TestCase):
    """Deterministic faults injected inside an unfinished local calculation."""

    def run_worker(self, hook, *, changes=None, send_command=True):
        stopping, running = threading.Event(), threading.Event()
        parent, child = mp.Pipe()
        sends, messages = [], []
        config = driver_config()
        config.update(changes or {})

        def request(sequence=1, epoch=1):
            parent.send(dict(kind='command', sequence=sequence, epoch=epoch, source='human',
                requested_monotonic_ns=time.monotonic_ns(), action=[1., 0, 0, 0, 0, 0]))

        class BoundaryArm(FakeArm):
            def inverse(self, pose, seed):
                result = super().inverse(pose, seed)
                hook('inverse', result, stopping, request)
                return result

            def forward_tcp(self, q):
                result = super().forward_tcp(q)
                hook('forward', q, stopping, request)
                return result

            def send(self, q):
                sends.append((stopping.is_set(), q.copy()))
                super().send(q)
                hook('send', q, stopping, request)

        worker = threading.Thread(target=_arm_worker, args=('left', validate_driver_config(config),
            BoundaryArm, child, queue.Queue(maxsize=2), stopping, running))
        worker.start()
        try:
            self.assertTrue(parent.poll(1))
            self.assertEqual(parent.recv()[0], 'prepared')
            parent.send({'kind': 'start'})
            self.assertTrue(parent.poll(1))
            self.assertEqual(parent.recv()[0], 'started')
            if send_command:
                request()
            running.set()
            worker.join(2)
            self.assertFalse(worker.is_alive())
            while parent.poll():
                try:
                    messages.append(parent.recv())
                except (EOFError, OSError):
                    break
        finally:
            stopping.set()
            worker.join(2)
            parent.close()
        return sends, messages

    def test_peer_stop_during_ik_prevents_send_and_dispatch_receipt(self):
        def hook(stage, q, stopping, request):
            if stage == 'inverse':
                stopping.set()
        sends, messages = self.run_worker(hook)
        self.assertFalse(any(flag or np.any(q) for flag, q in sends))
        self.assertNotIn('dispatched', [kind for kind, value in messages])

    def test_new_epoch_during_old_goal_calculation_discards_unsent_candidate(self):
        requested = False
        def hook(stage, q, stopping, request):
            nonlocal requested
            if stage == 'forward' and not requested:
                requested = True
                request(epoch=5)
            if stage == 'send':
                stopping.set()
        sends, messages = self.run_worker(hook, send_command=False)
        self.assertEqual(len(sends), 1)
        self.assertFalse(sends[0][0])
        self.assertAlmostEqual(sends[0][1][0], .0002)  # Exactly one limiter tick.
        receipts = [value for kind, value in messages if kind == 'dispatched']
        self.assertEqual(len(receipts), 1)
        self.assertEqual(receipts[0]['control_epoch'], 5)

    def test_second_outstanding_command_is_rejected_before_sdk_send(self):
        def hook(stage, q, stopping, request):
            if stage == 'inverse':
                request(sequence=2, epoch=2)
        sends, messages = self.run_worker(hook)
        self.assertFalse(any(np.any(q) for flag, q in sends))
        self.assertTrue(any(kind == 'error' and 'queued' in value for kind, value in messages))
        self.assertNotIn('dispatched', [kind for kind, value in messages])

    def test_slow_calculation_rechecks_feedback_request_and_servo_deadlines(self):
        cases = [({'feedback_timeout_s': .02, 'max_state_skew_s': .01}, 'feedback'),
                 ({'dispatch_timeout_s': .02}, 'Stale command'),
                 ({'max_lateness_s': .01}, 'send deadline'),
                 ({'command_timeout_s': .03, 'dispatch_timeout_s': .02,
                   'max_lateness_s': .01}, 'watchdog')]
        for changes, message in cases:
            with self.subTest(message=message):
                def hook(stage, q, stopping, request):
                    if stage == 'forward':
                        time.sleep(.04)
                sends, messages = self.run_worker(hook, changes=changes)
                self.assertFalse(sends)
                self.assertTrue(any(kind == 'error' and message in value for kind, value in messages), messages)
                self.assertNotIn('dispatched', [kind for kind, value in messages])


if __name__ == '__main__':
    unittest.main()
