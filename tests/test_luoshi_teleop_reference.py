"""Teleop setup uses the reference's actual start pose, not probe thresholds."""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import luoshi_action_chunk_probe as module
from luoshi_env.right_control import load_teleop_reference


class TeleopSetupTests(unittest.TestCase):
    def fixture(self, settings):
        robot, rt = Mock(), Mock()
        def ok(*args):
            args[-1].update(ec=0)
        for method in ('setOperateMode','setMotionControlMode','clearServoAlarm','setPowerState'):
            getattr(robot,method).side_effect=ok
        robot.powerState.side_effect=lambda ec: (ec.update(ec=0) or 'off')
        robot.getRtMotionController.return_value=rt
        for method in ('automaticErrorRecovery','setFilterFrequency','setEndEffectorFrame'):
            getattr(rt,method).side_effect=ok
        reference=SimpleNamespace(trans=[.02,0,0],rpy=[0,0,0],hasElbow=False,
            elbow=0.,confData=[],external=[])
        robot.cartPosture.side_effect=lambda frame,ec: (ec.update(ec=0) or reference)
        def transform(pose):
            matrix=np.eye(4);matrix[:3,3]=pose[:3]
            return matrix.ravel().tolist()
        sdk=SimpleNamespace(ArRobot=lambda:robot,PowerState=SimpleNamespace(on='on',off='off'),
            OperateMode=SimpleNamespace(automatic='auto'),MotionControlMode=SimpleNamespace(RtCommandMode='rt'),
            CoordinateType=SimpleNamespace(flangeInBase='flange'),utility=SimpleNamespace(postureToTransArray=transform),
            CartesianPosition=SimpleNamespace,
            RtSupportedFields=SimpleNamespace(jointPos_m='q',jointVel_m='dq',tcpPose_m='tcp'))
        probe=module.ProbeRobot(sdk,'test-robot','test-local',teleop_settings=settings)
        probe.home=probe.tcp=np.eye(4)
        probe.world_to_base=np.eye(3)
        probe.wait_power=Mock()
        # A different finite feedback pose: useful diagnostic, not a second cap.
        row=dict(tcp=transform([.04,0,0]),q=[0.]*7,dq=[0.]*7)
        return probe,rt,row

    def test_teleop_starts_at_current_pose_and_does_not_apply_probe_drift_guards(self):
        settings=load_teleop_reference()
        probe,rt,row=self.fixture(settings)
        with patch.object(module,'receive',return_value=row):
            self.assertIs(probe.prepare(1),row)
        self.assertEqual(probe.home[0,3],.02)
        np.testing.assert_array_equal(probe.player.command.pos,probe.home.ravel())
        self.assertEqual(rt.setFilterFrequency.call_args.args[:3],(settings['FILTER_HZ'],)*3)

    def test_finite_probe_keeps_its_separate_diagnostic_setup_checks(self):
        probe,_,row=self.fixture(None)
        with patch.object(module,'receive',return_value=row):
            with self.assertRaisesRegex(RuntimeError,'Robot moved while preparing'):
                probe.prepare(1)


if __name__=='__main__':
    unittest.main()
