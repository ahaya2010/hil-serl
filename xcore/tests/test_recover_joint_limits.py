"""双臂目标运动的离线测试：只加载函数定义，绝不导入真实 SDK。"""
import ast
import contextlib
import io
import math
from pathlib import Path
from types import SimpleNamespace
import unittest

SOURCE = Path(__file__).resolve().parents[1] / "example/recover_joint_limits.py"


class Clock:
    def __init__(self):
        self.now = 0.

    def monotonic(self):
        self.now += .01
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class Command:
    def __init__(self, target, speed, zone):
        self.target, self.speed, self.zone = target, speed, zone


class Robot:
    def __init__(self, name, events):
        self.name, self.events = name, events
        self.power, self.mode, self.state = "on", "manual", "rt"
        self.q = [1.] * 7
        self.command = None
        self.ignore_power_on = self.ignore_mode = self.reject_append = self.stalled = False
        self.moving_after_start = False

    def record(self, event, ec):
        ec["ec"] = 0
        self.events.append((self.name, event))

    def connectToRobot(self, ip, local):
        self.ip, self.local = ip, local
        self.events.append((self.name, "connect"))

    def setPowerState(self, on, ec):
        self.record(("power", on), ec)
        if not (on and self.ignore_power_on):
            self.power = "on" if on else "off"

    def powerState(self, ec):
        ec["ec"] = 0
        return self.power

    def setMotionControlMode(self, mode, ec):
        assert self.power == "off"
        self.record(("motion", mode), ec)
        if not self.ignore_mode:
            self.state = "idle"

    def operationState(self, ec):
        ec["ec"] = 0
        return self.state

    def setOperateMode(self, mode, ec):
        self.record(("mode", mode), ec)
        self.mode = mode

    def clearServoAlarm(self, ec):
        self.record("clear", ec)

    def moveReset(self, ec):
        self.record("reset", ec)

    def moveAppend(self, commands, identifier, ec):
        assert self.power == "on" and self.mode == "automatic" and len(commands) == 1
        self.record("append", ec)
        if self.reject_append:
            ec["ec"] = -35
        self.command = commands[0]

    def moveStart(self, ec):
        self.record("start", ec)
        if not self.stalled:
            self.q = self.command.target.copy()
        if self.moving_after_start:
            self.state = "moving"

    def jointPos(self, ec):
        ec["ec"] = 0
        return self.q.copy()

    def disconnectFromRobot(self, ec):
        self.record("disconnect", ec)


class TargetTests(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.left, self.right = Robot("left", self.events), Robot("right", self.events)
        robots = iter((self.left, self.right))
        sdk = SimpleNamespace(
            ArRobot=lambda: next(robots), MoveAbsJCommand=Command, PyString=lambda: "",
            PowerState=SimpleNamespace(on="on", off="off"),
            OperationState=SimpleNamespace(idle="idle"),
            MotionControlMode=SimpleNamespace(NrtCommandMode="nrt"),
            OperateMode=SimpleNamespace(automatic="automatic"))
        tree = ast.parse(SOURCE.read_text())
        self.ns = dict(sdk=sdk, math=math, time=Clock())
        for node in tree.body:
            if isinstance(node, ast.Assign):
                try:
                    value = ast.literal_eval(node.value)
                except (TypeError, ValueError):
                    continue
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        self.ns[target.id] = value
        definitions = ast.Module(body=[n for n in tree.body if isinstance(n, ast.FunctionDef)], type_ignores=[])
        exec(compile(definitions, str(SOURCE), "exec"), self.ns)
        self.ns["MOVE_TIMEOUT"] = .5
        self.output = io.StringIO()

    def run_script(self):
        with contextlib.redirect_stdout(self.output):
            self.ns["run"]()

    def test_independent_targets_speeds_and_both_queued_before_start(self):
        self.ns["LEFT_TARGET_RAD"] = [1.68, 0.76, -1.54, 1.52, 1.19, 0.73, 0.20]
        self.ns["RIGHT_TARGET_RAD"] = [-0.58, 1.02, -0.19, 1.15, -0.32, 0.42, -0.32]
        self.ns["LEFT_SPEED"], self.ns["RIGHT_SPEED"] = .01, .02
        self.run_script()
        self.assertNotEqual(self.left.ip, self.right.ip)
        for robot, key, speed in ((self.left, "LEFT_TARGET_RAD", .01), (self.right, "RIGHT_TARGET_RAD", .02)):
            self.assertEqual(robot.command.target, self.ns[key])  # rad 原样下发，禁止重复转换
            self.assertEqual(robot.command.jointSpeed, speed)
            self.assertEqual(robot.command.zone, 0.)
            self.assertEqual(robot.power, "off")
            self.assertLess(self.events.index((robot.name, "clear")), self.events.index((robot.name, ("power", True))))
            self.assertIn((robot.name, "disconnect"), self.events)
        self.assertLess(self.events.index(("right", "append")), self.events.index(("left", "start")))
        self.assertLess(self.events.index(("left", "start")), self.events.index(("right", "start")))
        self.assertIn("左臂到位反馈(rad)", self.output.getvalue())
        self.assertIn("右臂到位反馈(rad)", self.output.getvalue())

    def test_invalid_target_is_rejected_before_connect(self):
        self.ns["LEFT_TARGET_RAD"] = [0.] * 6
        with self.assertRaises(ValueError):
            self.run_script()
        self.assertEqual(self.events, [])

    def test_invalid_parameters_are_rejected_before_connect(self):
        for key, bad in (("RIGHT_SPEED", float("nan")), ("MOVE_TIMEOUT", -1.), ("TARGET_TOL_DEG", float("inf"))):
            with self.subTest(key=key):
                original = self.ns[key]
                self.ns[key] = bad
                with self.assertRaises(ValueError):
                    self.run_script()
                self.assertEqual(self.events, [])
                self.ns[key] = original

    def test_power_on_failure_does_not_start_motion(self):
        self.right.ignore_power_on = True
        with self.assertRaises(TimeoutError):
            self.run_script()
        self.assertNotIn(("left", "start"), self.events)
        self.assertNotIn(("right", "start"), self.events)

    def test_stale_mode_does_not_start_motion(self):
        self.left.ignore_mode = True
        with self.assertRaises(TimeoutError):
            self.run_script()
        self.assertNotIn(("left", ("power", True)), self.events)
        self.assertNotIn(("right", "start"), self.events)

    def test_right_queue_rejection_prevents_both_starts(self):
        self.right.reject_append = True
        with self.assertRaisesRegex(RuntimeError, "-35"):
            self.run_script()
        self.assertNotIn(("left", "start"), self.events)
        self.assertNotIn(("right", "start"), self.events)

    def test_idle_but_not_at_target_times_out(self):
        self.right.stalled = True
        with self.assertRaisesRegex(TimeoutError, "未在限定时间内到位"):
            self.run_script()
        self.assertNotIn("两臂已到目标", self.output.getvalue())

    def test_position_at_target_but_still_moving_times_out(self):
        self.left.moving_after_start = True
        with self.assertRaisesRegex(TimeoutError, "未在限定时间内到位"):
            self.run_script()
        self.assertNotIn("两臂已到目标", self.output.getvalue())

    def test_old_degree_scaled_position_is_not_accepted_as_radian_target(self):
        self.left.stalled = True
        self.left.q = [math.radians(v) for v in self.ns["LEFT_TARGET_RAD"]]
        with self.assertRaisesRegex(TimeoutError, "未在限定时间内到位"):
            self.run_script()
        self.assertEqual(self.left.command.target, self.ns["LEFT_TARGET_RAD"])
        self.assertNotIn("左臂到位反馈(rad)", self.output.getvalue())


if __name__ == "__main__":
    unittest.main()
