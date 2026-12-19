"""插拔预备位置离线测试，不导入 SDK、不连接机器人。"""

import contextlib
import importlib.util
import io
import json
import math
from pathlib import Path
from types import SimpleNamespace
import unittest
import tempfile
from unittest.mock import patch

import numpy as np


SOURCE = Path(__file__).resolve().parents[1] / "example/insertion_ready.py"
SPEC = importlib.util.spec_from_file_location("insertion_ready", SOURCE)
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


class Utility:
    @staticmethod
    def postureToTransArray(pose):
        x, y, z, rx, ry, rz = pose
        cx, cy, cz = np.cos([rx, ry, rz])
        sx, sy, sz = np.sin([rx, ry, rz])
        result = np.eye(4)
        result[:3, :3] = np.array([
            [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
            [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
            [-sy, cy * sx, cy * cx],
        ])
        result[:3, 3] = [x, y, z]
        return result.ravel().tolist()

    @staticmethod
    def transArrayToPosture(values):
        matrix = np.asarray(values).reshape(4, 4)
        return list(matrix[:3, 3]) + [
            math.atan2(matrix[2, 1], matrix[2, 2]),
            math.asin(-matrix[2, 0]),
            math.atan2(matrix[1, 0], matrix[0, 0]),
        ]

    @staticmethod
    def FlanInBaseToEndInRef(base, toolset, flange):
        flange_matrix = np.asarray(Utility.postureToTransArray(flange)).reshape(4, 4)
        tcp = np.asarray(Utility.postureToTransArray(toolset.end.trans + toolset.end.rpy)).reshape(4, 4)
        return Utility.transArrayToPosture((flange_matrix @ tcp).ravel())


class Pose:
    def __init__(self, values):
        self.trans, self.rpy = list(values[:3]), list(values[3:])
        self.elbow, self.hasElbow = 0.3, True
        self.confData, self.external = [1] * 8, []


class Robot:
    def __init__(self):
        self.pose = [0.4, -0.1, 0.5, 0.2, -0.3, 0.4]
        self.initial = self.pose.copy()
        self.joints = self.pose + [0.0]  # 模拟正逆解：前六个关节值编码位姿。
        self.power = "on"
        self.state = "idle"
        self.targets = []
        self.events = []
        self.fail_ik = False
        self.reject_append = False
        self.stall = False

    def connectToRobot(self, ip, local):
        self.events.append(("connect", ip, local))

    def operationState(self, ec):
        ec["ec"] = 0
        return self.state

    def toolset(self, ec):
        ec["ec"] = 0
        return SimpleNamespace(end=Pose([0] * 6))

    def baseFrame(self, ec):
        ec["ec"] = 0
        return [0] * 6

    def cartPosture(self, coordinate, ec):
        ec["ec"] = 0
        return Pose(self.pose)

    def setPowerState(self, power, ec):
        ec["ec"] = 0
        self.power = "on" if power else "off"
        self.events.append(("power", power))

    def powerState(self, ec):
        ec["ec"] = 0
        return self.power

    def setMotionControlMode(self, mode, ec):
        ec["ec"] = 0

    setOperateMode = setMotionControlMode

    def clearServoAlarm(self, ec):
        ec["ec"] = 0

    moveReset = clearServoAlarm

    def jointPos(self, ec):
        ec["ec"] = 0
        return self.joints.copy()

    def model(self):
        return self

    def calcIk(self, target, toolset, ec):
        ec["ec"] = -1 if self.fail_ik else 0
        return target.trans + target.rpy + [0.0]

    def moveAppend(self, commands, identifier, ec):
        ec["ec"] = -1 if self.reject_append else 0
        self.target = commands[0].target
        self.targets.append(self.target)

    def moveStart(self, ec):
        ec["ec"] = 0
        if not self.stall:
            self.joints = self.target.copy()
            self.pose = self.joints[:6]

    def stop(self, ec):
        ec["ec"] = 0
        self.events.append("stop")

    def disconnectFromRobot(self, ec):
        ec["ec"] = 0
        self.events.append("disconnect")


class InsertionReadyTests(unittest.TestCase):
    def setUp(self):
        self.robot = Robot()
        self.created = []

        def factory():
            self.created.append(self.robot)
            return self.robot

        sdk = SimpleNamespace(
            ArRobot=factory, utility=Utility, CartesianPosition=Pose,
            CoordinateType=SimpleNamespace(endInRef="end", flangeInBase="flange"),
            PowerState=SimpleNamespace(on="on", off="off"),
            OperationState=SimpleNamespace(idle="idle"),
            MotionControlMode=SimpleNamespace(NrtCommandMode="nrt"),
            OperateMode=SimpleNamespace(automatic="auto"), PyString=lambda: "",
            MoveAbsJCommand=lambda target, speed, zone: SimpleNamespace(target=target),
        )
        self.saved = dict(
            version=1, left_ip="left-controller", captured_at="2026-10-28T10:41:11+08:00",
            joint_rad=self.robot.joints.copy(), flange_in_base=self.robot.initial.copy(),
            tcp_in_flange=[0] * 6, end_in_ref=self.robot.initial.copy(),
            elbow=0.3, has_elbow=True, conf_data=[1] * 8, external=[],
        )
        self.session = module.InsertionReady(sdk, "left-controller", "local-host", self.saved)
        self.output = io.StringIO()
        contexts = contextlib.ExitStack()
        self.addCleanup(contexts.close)
        contexts.enter_context(contextlib.redirect_stdout(self.output))
        contexts.enter_context(contextlib.redirect_stderr(self.output))

    def test_boundaries_and_invalid_inputs(self):
        boundary = [10, -10, 10, 0.1, -0.1, 0.1]
        self.assertEqual(module.parse_offsets(boundary), boundary)
        for axis in range(6):
            limit = 10 if axis < 3 else 0.1
            for invalid in (limit + 0.000001, -limit - 0.000001, float("nan"), float("inf")):
                values = [0] * 6
                values[axis] = invalid
                with self.subTest(axis=axis, value=invalid), self.assertRaises(ValueError):
                    module.parse_offsets(values)
        for values in ([0] * 5, [0] * 7, ["bad"] * 6):
            with self.assertRaises(ValueError):
                module.parse_offsets(values)

    def test_no_arguments_reads_sibling_addresses_without_executing_it(self):
        source = 'LEFT_IP = "left-host"\nLOCAL_IP = "local-host"\nraise RuntimeError("must not execute")'
        with patch.object(Path, "read_text", return_value=source), patch.dict(module.os.environ, {}, clear=True):
            args = module.parse_args([])
        self.assertEqual((args.left_ip, args.local_ip, args.offsets), ("left-host", "local-host", []))

    def test_address_override_priority(self):
        with patch.object(module, "read_default_ips", return_value={"LEFT_IP": "default-left", "LOCAL_IP": "default-local"}):
            with patch.dict(module.os.environ, {"XCORE_LEFT_IP": "env-left", "XCORE_LOCAL_IP": "env-local"}):
                args = module.parse_args([])
                self.assertEqual((args.left_ip, args.local_ip), ("env-left", "env-local"))
                args = module.parse_args(["--left-ip", "cli-left", "--local-ip", "cli-local"])
                self.assertEqual((args.left_ip, args.local_ip), ("cli-left", "cli-local"))

    def test_fixed_home_and_invalid_input_returns_home_only_left_connected(self):
        self.robot.pose = [0.2, 0.1, 0.3, 0, 0, 0]
        self.robot.joints = self.robot.pose + [0.0]
        self.session.start()
        home = self.session.home.copy()
        self.assertTrue(self.session.apply([2, 0, 0, 0, 0, 0]))
        self.assertTrue(self.session.apply([3, 0, 0, 0, 0, 0]))
        np.testing.assert_allclose(self.robot.pose[:3], [0.4, -0.07, 0.5])
        self.assertFalse(self.session.apply([10.1, 0, 0, 0, 0, 0]))
        np.testing.assert_allclose(self.robot.pose, self.robot.initial)
        np.testing.assert_array_equal(self.session.home, home)
        self.assertEqual(len(self.created), 1)
        self.assertEqual(self.robot.events[0], ("connect", "left-controller", "local-host"))
        self.assertEqual(len(self.robot.targets), 3)
        self.session.close()
        self.assertEqual(self.robot.power, "off")
        self.assertEqual(self.robot.events[-1], "disconnect")

    def test_axis_mapping_and_nonzero_initial_orientation(self):
        home = np.asarray(Utility.postureToTransArray(self.robot.initial)).reshape(4, 4)
        target = module.offset_pose(home, [1, 2, 3, 0, 0, 0.1], Utility)
        np.testing.assert_allclose(target[:3, 3], [0.42, -0.09, 0.53])
        delta = np.asarray(Utility.postureToTransArray([0, 0, 0, 0, 0, 0.1])).reshape(4, 4)
        np.testing.assert_allclose(target[:3, :3], delta[:3, :3] @ home[:3, :3])

    def test_configured_tcp_is_preserved(self):
        self.session.start()
        self.session.toolset = SimpleNamespace(end=Pose([0.02, -0.01, 0.1, 0.2, 0, 0]))
        self.session.tcp = self.session.matrix(self.session.toolset.end)
        self.session.tcp_inverse = np.linalg.inv(self.session.tcp)
        target = module.offset_pose(self.session.home, [1, 0, 0, 0.05, 0, 0], Utility)
        pose = self.session.command_pose(target)
        np.testing.assert_allclose(self.session.matrix(pose), target, atol=1e-12)
        self.assertEqual(pose.elbow, 0.3)
        self.assertEqual(pose.confData, [1] * 8)

    def test_failed_return_is_not_reported_as_success(self):
        self.session.start()
        self.session.apply([2, 0, 0, 0, 0, 0])
        self.robot.reject_append = True
        with self.assertRaises(RuntimeError):
            self.session.apply([float("nan")] * 6)
        self.assertNotIn("已恢复默认位置", self.output.getvalue())
        self.assertEqual(self.robot.joints, self.robot.targets[0])

    def test_restart_restores_saved_joint_configuration_without_recapture(self):
        for position in ([0.2, 0.1, 0.3, 0, 0, 0], [0.5, 0.2, 0.1, 0.1, 0.2, 0.3]):
            robot = Robot()
            robot.pose, robot.joints = position, position + [1.0]
            sdk = SimpleNamespace(**vars(self.session.sdk))
            sdk.ArRobot = lambda: robot
            session = module.InsertionReady(sdk, "left-controller", "local-host", self.saved)
            session.start()
            robot.fail_ik = True  # 零偏移必须直接使用保存的关节角，不重新求解。
            session.apply([0] * 6)
            self.assertEqual(robot.joints, self.saved["joint_rad"])
            session.close()

    def test_reference_file_persists_and_missing_file_is_not_replaced(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reference.json"
            with self.assertRaisesRegex(ValueError, "不能用当前位置替代"):
                module.load_reference(path)
            self.assertFalse(path.exists())
            path.write_text(json.dumps(self.saved))
            self.assertEqual(module.load_reference(path), self.saved)
            self.saved["joint_rad"][0] = float("nan")
            path.write_text(json.dumps(self.saved))
            with self.assertRaises(ValueError):
                module.load_reference(path)

    def test_unreachable_offset_does_not_start_motion(self):
        self.session.start()
        self.robot.fail_ik = True
        with self.assertRaises(RuntimeError):
            self.session.apply([3, 2, 1, 0.05, 0.05, 0])
        self.assertEqual(self.robot.targets, [])

    def test_timeout_stops_and_powers_off_on_cleanup(self):
        self.session.start()
        self.robot.stall = True
        with patch.object(module, "MOVE_TIMEOUT", 0.001):
            with self.assertRaises(TimeoutError):
                try:
                    self.session.apply([2, 0, 0, 0, 0, 0])
                finally:
                    self.session.close()
        self.assertIn("stop", self.robot.events)
        self.assertEqual(self.robot.power, "off")

    def test_busy_robot_is_not_taken_over(self):
        self.robot.state = "moving"
        with self.assertRaises(RuntimeError):
            self.session.start()
        self.session.close()
        self.assertNotIn("stop", self.robot.events)
        self.assertEqual(self.robot.power, "on")


if __name__ == "__main__":
    unittest.main()
