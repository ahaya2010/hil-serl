"""Fault telemetry and shutdown ordering, using fake SDKs only."""

import ctypes
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import sys
import tempfile
from threading import Event, Thread
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import luoshi_action_chunk_probe as probe_module
import luoshi_right_hil as recorder
from luoshi_env.right_control import VelocityPlayer, measured_motion_metrics
from usb_insertion.session_lock import hardware_session


def blocked_cleanup_worker(root, channel, status, stop):
    """Simulate a native shutdown call holding the GIL after a fault."""
    class Probe:
        power_on_confirmed = False
        power_off_confirmed = False

        def __init__(self, *args, **kwargs):
            pass

        def inspect(self):
            raise RuntimeError('injected precise robot fault')

        def close(self, progress):
            progress('cleanup_stopLoop')
            # PyDLL deliberately retains the GIL, like a blocking SDK binding.
            ctypes.PyDLL(None).usleep(1_500_000)
            return ['injected cleanup error']

    with patch.dict(sys.modules, {'Release': SimpleNamespace(),
        'Release.linux': SimpleNamespace(xCoreSDK_python=object())}), \
        patch.object(probe_module, 'ProbeRobot', Probe):
        recorder.robot_process(root, 'live', root, 'test-shutdown-host', 'test-local',
            True, None, channel, mp.get_context('spawn').Queue(), stop,
            SimpleNamespace(value=time.monotonic()), status)


class ShutdownTests(unittest.TestCase):
    def stopped_sdk_fixture(self, failing=None):
        """The SDK ended callback dispatch, but teardown still has to run."""
        calls = []
        def operation(name, result=None):
            def call(*args):
                calls.append(name)
                if name == failing:
                    raise RuntimeError('injected ' + name + ' failure')
                if args and isinstance(args[-1], dict):
                    args[-1].update(ec=0)
                return result
            return call
        robot = SimpleNamespace(
            setPowerState=operation('power_off'), powerState=operation('power_state', 'off'),
            setMotionControlMode=operation('idle'), jointVel=operation('joint_vel', [0.]*7),
            operationState=operation('state', 'idle'),
            stopReceiveRobotState=operation('stop_receive'), disconnectFromRobot=operation('disconnect'))
        sdk = SimpleNamespace(ArRobot=lambda: robot, PowerState=SimpleNamespace(off='off'),
            MotionControlMode=SimpleNamespace(Idle='idle'), OperationState=SimpleNamespace(idle='idle'))
        probe = probe_module.ProbeRobot(sdk, 'test-host', 'test-local')
        probe.active = probe.owned = probe.receiving = probe.connected = True
        probe.player = SimpleNamespace(running=True, finished=Mock(wait=Mock(return_value=False)))
        probe.rt = SimpleNamespace(stopMove=operation('stop_move'), stopLoop=operation('stop_loop'))
        return probe, calls

    def test_missing_callback_does_not_fail_completed_native_teardown(self):
        probe, calls = self.stopped_sdk_fixture()
        self.assertEqual(probe.close(), [])
        self.assertFalse(probe.callback_finish_observed)
        self.assertEqual(len(probe.cleanup_warnings), 1)
        self.assertTrue(probe.power_off_confirmed)
        self.assertEqual(set(probe.cleanup_checks.values()), {True})
        self.assertLess(calls.index('power_off'), calls.index('stop_loop'))
        self.assertEqual(calls[-1], 'disconnect')

    def test_missing_callback_never_hides_native_teardown_failure(self):
        for stage, check in [('stop_move', 'stop_move'), ('power_off', 'power_off'),
                             ('stop_loop', 'stop_loop'), ('idle', 'idle_stationary'),
                             ('stop_receive', 'stop_receive'), ('disconnect', 'disconnect')]:
            with self.subTest(stage=stage):
                probe, calls = self.stopped_sdk_fixture(failing=stage)
                errors = probe.close()
                self.assertTrue(any('injected ' + stage + ' failure' in e for e in errors))
                self.assertFalse(probe.cleanup_checks[check])
                self.assertEqual(calls[-1], 'disconnect')
                self.assertEqual(len(probe.cleanup_warnings), 1)

    def test_fault_and_stage_arrive_before_gil_blocking_cleanup_returns(self):
        context = mp.get_context('spawn')
        channel, stop = context.Queue(), context.Event()
        reader, writer = context.Pipe(duplex=False)
        with tempfile.TemporaryDirectory() as directory:
            worker = context.Process(target=blocked_cleanup_worker,
                                     args=(directory, channel, writer, stop))
            worker.start()
            writer.close()
            try:
                self.assertTrue(reader.poll(5))
                fault = reader.recv()
                self.assertEqual(fault['phase'], 'stopping')
                self.assertIn('injected precise robot fault', fault['error'])
                self.assertTrue(reader.poll(1))
                stage = reader.recv()
                self.assertEqual(stage['phase'], 'cleanup_stopLoop')
                self.assertTrue(worker.is_alive())
                self.assertFalse((Path(directory)/'robot/report.json').exists())
                key = hashlib.sha256(b'test-shutdown-host').hexdigest()[:24]
                with self.assertRaisesRegex(RuntimeError, '已有采集'):
                    with hardware_session(Path('/tmp')/('luoshi-capture-'+key+'.lock')):
                        pass
                worker.join(timeout=5)
                self.assertEqual(worker.exitcode, 0)
                report = json.loads((Path(directory)/'robot/report.json').read_text())
                self.assertFalse(report['cleanup_confirmed'])
                self.assertIn('injected precise robot fault', report['error'])
            finally:
                if worker.is_alive():
                    worker.terminate()  # Test fixture owns no hardware.
                    worker.join(timeout=2)
                reader.close()
                channel.close()

    def test_finished_callback_and_power_off_precede_native_stoploop(self):
        calls, finished = [], Event()
        class Robot:
            def setPowerState(self, enabled, ec):
                self.assert_disabled = enabled is False
                calls.append('power_off')
                ec.update(ec=0)

            def powerState(self, ec):
                ec.update(ec=0)
                return 'off'

            def setMotionControlMode(self, mode, ec):
                calls.append('idle')
                ec.update(ec=0)

            def jointVel(self, ec):
                ec.update(ec=0)
                return [0.]*7

            def operationState(self, ec):
                ec.update(ec=0)
                return 'idle'

        robot = Robot()
        sdk = SimpleNamespace(ArRobot=lambda: robot, PowerState=SimpleNamespace(off='off'),
            MotionControlMode=SimpleNamespace(Idle='idle'), OperationState=SimpleNamespace(idle='idle'))
        probe = probe_module.ProbeRobot(sdk, 'test-host', 'test-local')
        probe.active = probe.owned = True
        probe.player = SimpleNamespace(running=True, finished=finished)
        def stop_move():
            self.assertTrue(finished.is_set())
            calls.append('stopMove')
        def stop_loop():
            self.assertTrue(probe.power_off_confirmed)
            self.assertTrue(robot.assert_disabled)
            calls.append('stopLoop')
        probe.rt = SimpleNamespace(stopMove=stop_move, stopLoop=stop_loop)
        def callback():
            while probe.player.running:
                time.sleep(.001)
            calls.append('finished_callback')
            finished.set()
        thread = Thread(target=callback)
        thread.start()
        try:
            self.assertEqual(probe.close(), [])
            self.assertEqual(calls, ['finished_callback', 'stopMove', 'power_off', 'stopLoop', 'idle'])
        finally:
            probe.player.running = False
            thread.join(timeout=1)

    def test_callback_finish_is_observable_on_stop_and_fault(self):
        command = SimpleNamespace(pos=np.eye(4).ravel().tolist(), setFinished=lambda: None)
        player = VelocityPlayer(np.eye(4), np.eye(3), command)
        player.running = False
        player.callback()
        self.assertTrue(player.finished.is_set())
        player = VelocityPlayer(np.eye(4), np.eye(3), command)
        player.callback()
        player.last_tick -= .1
        player.callback()
        self.assertTrue(player.finished.is_set())
        self.assertIn('callback gap', player.error)

    def test_large_measured_offsets_are_diagnostics_not_extra_motion_limits(self):
        player = SimpleNamespace(target=np.eye(4), home=np.eye(4))
        row = dict(tcp=np.eye(4).ravel().tolist(), dq=[.3]*7)
        metrics = measured_motion_metrics(row, player)
        self.assertEqual(metrics['max_joint_speed_rad_s'], .3)
        row['tcp'][3] = .2
        metrics = measured_motion_metrics(row, player)
        self.assertEqual(metrics['tracking_error_m'], .2)
        self.assertEqual(metrics['measured_displacement_m'], .2)


if __name__ == '__main__':
    unittest.main()
