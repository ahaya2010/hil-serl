"""不连接实机：位姿几何、陈旧输入、连续性及退出路径回归。"""
import contextlib
import io
import math
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import spacemouse_teleop as t


class GeometryTests(unittest.TestCase):
    def test_tool_translation_follows_rotated_tool(self):
        pose = np.eye(4)
        pose[:3, :3] = t.rotation_vector([0, 0, math.pi / 2])
        velocity = np.array([1, 0, 0, 0, 0, 0])
        local = t.integrate(pose, velocity, .01, "tool")
        base = t.integrate(pose, velocity, .01, "base")
        np.testing.assert_allclose(local[:3, 3], [0, .01, 0], atol=1e-10)
        np.testing.assert_allclose(base[:3, 3], [.01, 0, 0], atol=1e-10)

    def test_rotation_keeps_tcp_position_and_stays_orthonormal(self):
        pose = np.eye(4)
        pose[:3, 3] = [.4, -.2, .5]
        for _ in range(1000):
            pose = t.integrate(pose, np.array([0, 0, 0, .2, -.1, .3]), .02, "base")
        np.testing.assert_allclose(pose[:3, 3], [.4, -.2, .5])
        np.testing.assert_allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-10)
        self.assertAlmostEqual(np.linalg.det(pose[:3, :3]), 1.)

    def test_base_and_tool_rotations_differ_for_tilted_pose(self):
        pose = np.eye(4)
        pose[:3, :3] = t.rotation_vector([0, 0, math.pi / 2])
        velocity = np.array([0, 0, 0, 1, 0, 0])
        base = t.integrate(pose, velocity, .1, "base")
        tool = t.integrate(pose, velocity, .1, "tool")
        self.assertGreater(t.rotation_distance(base[:3, :3], tool[:3, :3]), .1)

    def test_deadzone_direction_and_combined_speed(self):
        mapping = t.rotation_vector([0, 0, math.pi / 2])
        np.testing.assert_allclose(t.filter_axes([.02] * 6, .08, mapping), np.zeros(6))
        result = t.filter_axes([1, 0, 0, 1, 0, 0], .08, mapping)
        np.testing.assert_allclose(result, [0, 1, 0, 0, 1, 0], atol=1e-12)
        result = t.filter_axes([1] * 6, .08, mapping)
        self.assertAlmostEqual(np.linalg.norm(result[:3]), 1.)
        self.assertAlmostEqual(np.linalg.norm(result[3:]), 1.)
        with self.assertRaises(ValueError):
            t.filter_axes([math.nan] * 6, .08, mapping)


class InputTests(unittest.TestCase):
    def sample(self, pressed, value=0., stamp=10.):
        return t.Sample((value, 0, 0, 0, 0, 0), (int(pressed),), stamp, stamp)

    def test_starting_with_held_button_never_arms(self):
        gate = t.Deadman(0, .08)
        self.assertFalse(gate.update(self.sample(True), 10.))
        self.assertFalse(gate.update(self.sample(True, .5), 10.))
        self.assertFalse(gate.update(self.sample(False), 10.))
        self.assertTrue(gate.update(self.sample(True), 10.))
        self.assertTrue(gate.update(self.sample(True, .5), 10.))

    def test_release_requires_neutral_before_next_press(self):
        gate = t.Deadman(0, .08)
        gate.update(self.sample(False), 10.)
        gate.update(self.sample(True), 10.)
        self.assertFalse(gate.update(self.sample(False, .5), 10.))
        self.assertFalse(gate.update(self.sample(True, .5), 10.))
        self.assertFalse(gate.update(self.sample(True), 10.))

    def test_stale_neutral_disarms_and_stale_nonzero_raises(self):
        gate = t.Deadman(0, .08)
        gate.update(self.sample(False), 10.)
        gate.update(self.sample(True), 10.)
        self.assertFalse(gate.update(self.sample(True), 12.))
        self.assertFalse(gate.update(self.sample(True, .5, 12.), 12.))
        gate.update(self.sample(False, stamp=12.), 12.)
        gate.update(self.sample(True, stamp=12.), 12.)
        with self.assertRaisesRegex(RuntimeError, "超时"):
            gate.update(self.sample(True, .5, 12.), 13.)

    def test_reader_copies_mutable_state_and_button_reports_do_not_refresh_motion(self):
        reader = t.MouseReader.__new__(t.MouseReader)
        reader.lock = threading.Lock()
        reader.latest = t.Sample()
        reader.reports = reader.motion_reports = reader.nonzero_reports = 0
        state = SimpleNamespace(x=.2, y=0, z=0, roll=0, pitch=0, yaw=0, buttons=[1])
        reader._packet(state)
        reader._motion(state)
        motion_at = reader.latest.motion_at
        state.x = .8
        state.buttons[0] = 0
        self.assertEqual(reader.latest.axes[0], .2)
        self.assertEqual(reader.latest.buttons, (1,))
        reader._packet(state)
        self.assertEqual(reader.latest.motion_at, motion_at)


class MotionTests(unittest.TestCase):
    def make_link(self):
        link = t.RobotLink.__new__(t.RobotLink)
        link.args = t.parse_args(["--mode", "check", "--arm", "left"])
        link.q = np.zeros(7)
        link.q_velocity = np.zeros(7)
        link.cart_velocity = np.zeros(6)
        link.target = link.home = np.eye(4)
        link.robot = SimpleNamespace(jointPos=lambda ec: (ec.update(ec=0), np.zeros(7))[1])
        link.rt = SimpleNamespace(hasMotionError=lambda: False)
        link.solve = lambda pose: np.zeros(7)
        link.sent = []
        link.send = lambda q: link.sent.append(q.copy())
        link.halted = False
        link.halt = lambda: setattr(link, "halted", True)
        return link

    def test_ik_branch_jump_never_sent_or_committed(self):
        link = self.make_link()
        link.solve = lambda pose: np.ones(7)
        with self.assertRaisesRegex(RuntimeError, "速度"):
            link.step(np.ones(6), time.monotonic(), lambda: False)
        self.assertFalse(link.sent)
        np.testing.assert_array_equal(link.target, np.eye(4))

    def test_button_release_during_ik_discards_pending_motion(self):
        link = self.make_link()
        self.assertFalse(link.step(np.ones(6), time.monotonic(), lambda: True))
        self.assertTrue(link.halted)
        self.assertFalse(link.sent)

    def test_late_command_never_catches_up(self):
        link = self.make_link()
        with self.assertRaisesRegex(RuntimeError, "超期"):
            link.step(np.zeros(6), time.monotonic() - .1, lambda: False)
        self.assertFalse(link.sent)

    def test_workspace_bound_rejects_before_ik(self):
        link = self.make_link()
        link.args.max_distance = .000001
        with self.assertRaisesRegex(RuntimeError, "平移范围"):
            link.step(np.array([1, 0, 0, 0, 0, 0]), time.monotonic(), lambda: False)
        self.assertFalse(link.sent)

    def test_check_does_not_power_off_on_close(self):
        link = self.make_link()
        link.owns_control = False
        link.connected = True
        calls = []
        link.robot = SimpleNamespace(disconnectFromRobot=lambda ec: (ec.update(ec=0), calls.append("disconnect")))
        t.RobotLink.close(link)
        self.assertEqual(calls, ["disconnect"])

    def test_failed_stop_still_attempts_servo_stop_and_power_off(self):
        link = self.make_link()
        link.owns_control = link.connected = link.moving = link.servo = True
        calls = []
        def fail():
            calls.append("stop")
            raise RuntimeError("stop failed")
        def power(value, ec):
            calls.append(("power", value))
            ec.update(ec=0)
        link.rt = SimpleNamespace(stopMove=fail, stopServoJoint=lambda: calls.append("servo"))
        link.robot = SimpleNamespace(setPowerState=power, powerState=lambda ec: None,
                                     setMotionControlMode=lambda value, ec: ec.update(ec=0),
                                     disconnectFromRobot=lambda ec: ec.update(ec=0))
        link.sdk = SimpleNamespace(PowerState=SimpleNamespace(off=0), MotionControlMode=SimpleNamespace(Idle=0))
        link.wait_state = lambda method, value: None
        with self.assertRaisesRegex(RuntimeError, "stop failed"):
            t.RobotLink.close(link)
        self.assertEqual(calls, ["stop", "servo", ("power", False)])

    def test_live_mode_requires_explicit_arm_and_execute(self):
        for argv in (["--mode", "teleop"], ["--mode", "teleop", "--arm", "left"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                t.parse_args(argv)
        self.assertEqual(t.parse_args([]).mode, "monitor")


class NativeSdkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import xCoreSDK_python
        except ImportError:
            raise unittest.SkipTest("未安装本地 SDK")
        cls.sdk = xCoreSDK_python

    def test_native_cartesian_populates_both_representations(self):
        reference = self.sdk.CartesianPosition([0.] * 6)
        reference.elbow = .3
        reference.confData = [0] * 8
        pose = np.eye(4)
        pose[:3, :3] = t.rotation_vector([.1, .2, .3])
        pose[:3, 3] = [.3, -.2, .4]
        result = t.cartesian(self.sdk, pose, reference)
        np.testing.assert_allclose(t.pose_matrix(self.sdk, result), pose, atol=1e-12)
        np.testing.assert_allclose(np.array(result.pos).reshape(4, 4), pose)
        self.assertTrue(result.hasElbow)
        self.assertAlmostEqual(result.elbow, .3)

    def test_tcp_rotation_compensates_flange_translation(self):
        tcp = np.eye(4)
        tcp[2, 3] = .2
        flange = np.eye(4)
        target = t.integrate(flange @ tcp, np.array([0, 0, 0, 1, 0, 0]), .1, "tool")
        new_flange = target @ np.linalg.inv(tcp)
        self.assertGreater(np.linalg.norm(new_flange[:3, 3]), .01)
        np.testing.assert_allclose((new_flange @ tcp)[:3, 3], [.0, .0, .2])


if __name__ == "__main__":
    unittest.main()
