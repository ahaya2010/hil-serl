"""Reject safety-stop startup before mutations and surface delayed child errors."""

import json
import os
from pathlib import Path
from queue import Queue
import signal
import sys
import tempfile
from threading import Event
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import luoshi_action_chunk_probe as probe_module
import luoshi_right_hil as recorder


class FakeRobot:
    def __init__(self,state):
        self.state,self.calls=state,[]

    def powerState(self,ec):
        self.calls.append('powerState')
        ec.update(ec=0)
        return self.state

    def disconnectFromRobot(self,ec):
        self.calls.append('disconnectFromRobot')
        ec.update(ec=0)

    def __getattr__(self,name):
        raise AssertionError('Unexpected SDK operation before power-state guard: '+name)


class Channel(Queue):
    def close(self):
        pass

    def join_thread(self):
        pass


def fake_sdk(robot):
    return SimpleNamespace(ArRobot=lambda:robot,PowerState=SimpleNamespace(on='on',off='off'))


class StartupTests(unittest.TestCase):
    def test_estop_safety_stop_and_unknown_reject_before_control_ownership(self):
        for state in ('PowerState.estop','PowerState.gstop','PowerState.unknown'):
            with self.subTest(state=state):
                robot=FakeRobot(state)
                probe=probe_module.ProbeRobot(fake_sdk(robot),'test-robot','test-local')
                with self.assertRaisesRegex(RuntimeError,'Start blocked.*'+state):
                    probe.prepare(1)
                self.assertFalse(probe.owned)
                self.assertFalse(probe.power_on_confirmed)
                self.assertEqual(robot.calls,['powerState'])

    def test_sdk_error_retains_operation_name_and_original_reason(self):
        probe=probe_module.ProbeRobot(fake_sdk(FakeRobot('off')),'test-robot','test-local')
        def setOperateMode(mode,ec):
            ec.update(ec=-3,message='The robot is in EStop state, please recover.')
        with self.assertRaisesRegex(RuntimeError,'setOperateMode:.*EStop'):
            probe.call(setOperateMode,'auto')

    def test_delayed_worker_cause_survives_generic_parent_startup_failure(self):
        children=dict(robot=dict(error='RuntimeError: power_state=PowerState.estop'))
        original='RuntimeError: Robot startup failed'
        result=recorder.with_worker_errors(original,children)
        self.assertIn('PowerState.estop',result)
        self.assertIn(original,result)
        self.assertEqual(recorder.with_worker_errors(result,children),result)
        self.assertIn('PowerState.estop',recorder.with_worker_errors(None,children))

    def test_robot_worker_reports_no_confirmed_enable_or_motion_on_estop(self):
        robot=FakeRobot('PowerState.estop')
        sdk=fake_sdk(robot)
        def inspect(probe):
            probe.connected=True
            return dict(operation_state='idle',power_state=robot.state)
        original_cwd=Path.cwd()
        original_path=list(sys.path)
        original_signal=signal.getsignal(signal.SIGINT)
        channel,stop=Channel(),Event()
        with tempfile.TemporaryDirectory() as directory:
            try:
                with patch.dict(sys.modules,{'Release':SimpleNamespace(),
                    'Release.linux':SimpleNamespace(xCoreSDK_python=sdk)}), \
                    patch.object(probe_module.ProbeRobot,'inspect',inspect):
                    # Test fixture skips HID only; all SDK access is fake.
                    recorder.robot_process(directory,'live',directory,'test-robot','test-local',True,None,
                        channel,Channel(),stop,SimpleNamespace(value=time.monotonic()))
                report=json.loads((Path(directory)/'robot/report.json').read_text())
                self.assertTrue(report['motion_requested'])
                self.assertFalse(report['motion_enabled'])
                self.assertFalse(report['power_on_confirmed'])
                self.assertFalse(report['rt_loop_started'])
                self.assertEqual(report['failed_phase'],'prepare_robot')
                self.assertEqual(report['submitted_commands'],0)
                self.assertTrue(report['cleanup_confirmed'])
                self.assertEqual(robot.calls,['powerState','disconnectFromRobot'])
                self.assertIn('PowerState.estop',channel.get_nowait()['error'])
                self.assertTrue(stop.is_set())
            finally:
                os.chdir(original_cwd)
                sys.path[:]=original_path
                signal.signal(signal.SIGINT,original_signal)


if __name__=='__main__':
    unittest.main()
