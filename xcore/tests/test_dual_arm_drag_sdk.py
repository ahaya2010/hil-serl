"""只执行源码中的函数定义，注入模拟 SDK；不导入真实 SDK、不连接机器人。"""
import ast
import contextlib
import io
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

SOURCE = Path(__file__).resolve().parents[1] / "example/dual_arm_drag_sdk.py"


class Robot:
    def __init__(self):
        self.events = []
        self.power, self.mode, self.state = "on", "automatic", "rt"
        self.velocity = [0.] * 7
        self.result = "rt"
        self.active = self.ignore_idle = False
        self.enable_error = self.disable_error = self.connect_error = False

    def connectToRobot(self, ip, local):
        self.events.append(("connect", ip, local))
        if self.connect_error:
            raise RuntimeError("connect failure")

    def powerState(self, ec):
        ec["ec"] = 0
        return self.power

    def jointVel(self, ec):
        ec["ec"] = 0
        return self.velocity.copy()

    def operationState(self, ec):
        ec["ec"] = 0
        return self.state

    def operateMode(self, ec):
        ec["ec"] = 0
        return self.mode

    def setPowerState(self, on, ec):
        self.events.append(("power", on))
        self.power = "on" if on else "off"
        ec["ec"] = 0

    def setMotionControlMode(self, mode, ec):
        assert self.power == "off"
        self.events.append(("motion", mode))
        if not self.ignore_idle:
            self.state = "idle"
        ec["ec"] = 0

    def setOperateMode(self, mode, ec):
        self.events.append(("mode", mode))
        self.mode = mode
        ec["ec"] = 0

    def clearServoAlarm(self, ec):
        self.events.append(("clear",))
        ec["ec"] = 0

    def enableDrag(self, space, kind, ec, free):
        assert self.state == "idle" and self.power == "off" and self.mode == "manual"
        self.events.append(("enable", space, kind, free))
        self.active = True  # 也模拟控制器接收后才报告失败的情况。
        self.state = self.result
        ec["ec"] = -515 if self.enable_error else 0

    def disableDrag(self, ec):
        self.events.append(("disable",))
        if self.disable_error:
            raise RuntimeError("disable failure")
        self.active = False
        self.state = "idle"
        ec["ec"] = 0

    def disconnectFromRobot(self, ec):
        self.events.append(("disconnect",))
        ec["ec"] = 0


class Clock:
    def __init__(self, robots):
        self.now = 0.
        self.robots = robots
        self.monitor_cycles = 0
        self.change_during_drag = None

    def monotonic(self):
        self.now += .01
        return self.now

    def sleep(self, seconds):
        self.now += seconds
        if all(r.active and r.state in ("drag", "rt") for r in self.robots):
            self.monitor_cycles += 1
            if self.change_during_drag:
                change, self.change_during_drag = self.change_during_drag, None
                change()
            elif self.monitor_cycles >= 2:
                raise KeyboardInterrupt()


class DragTests(unittest.TestCase):
    def setUp(self):
        self.left, self.right = Robot(), Robot()
        self.clock = Clock((self.left, self.right))
        robots = iter((self.left, self.right))
        sdk = SimpleNamespace(
            ArRobot=lambda: next(robots),
            MotionControlMode=SimpleNamespace(Idle="idle", NrtCommandMode="nrt"),
            OperationState=SimpleNamespace(idle="idle", drag="drag", rtControlling="rt"),
            PowerState=SimpleNamespace(off="off", on="on"),
            OperateMode=SimpleNamespace(manual="manual"))
        tree = ast.parse(SOURCE.read_text())
        self.ns = dict(sdk=sdk, time=self.clock, math=math, sys=sys)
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
        self.output = io.StringIO()

    def run_script(self):
        with contextlib.redirect_stdout(self.output), contextlib.redirect_stderr(self.output):
            self.ns["run"]()

    def assert_cleaned(self, robot, disabled=True):
        if disabled:
            self.assertIn(("disable",), robot.events)
        self.assertIn(("power", False), robot.events)
        self.assertEqual(robot.events[-1], ("disconnect",))
        self.assertNotIn(("power", True), robot.events)

    def test_rt_drag_accepted_only_after_reset_and_successful_enable(self):
        self.run_script()
        self.assertGreaterEqual(self.clock.monitor_cycles, 2)
        for robot in (self.left, self.right):
            events = robot.events
            self.assertLess(events.index(("power", False)), events.index(("motion", "idle")))
            self.assertLess(events.index(("motion", "idle")), events.index(("motion", "nrt")))
            self.assertLess(events.index(("motion", "nrt")), events.index(("clear",)))
            self.assertLess(events.index(("clear",)), events.index(("enable", 0, 2, False)))
            self.assert_cleaned(robot)
        self.assertIn("双臂拖动指令已接受", self.output.getvalue())

    def test_standard_drag_and_free_parameter(self):
        self.left.result = self.right.result = "drag"
        self.ns["FREE_DRAG"] = True
        self.run_script()
        for robot in (self.left, self.right):
            self.assertIn(("enable", 0, 2, True), robot.events)
            self.assert_cleaned(robot)

    def test_persistent_old_rt_does_not_count_as_drag(self):
        self.left.ignore_idle = True
        with self.assertRaisesRegex(TimeoutError, "退出旧模式"):
            self.run_script()
        for robot in (self.left, self.right):
            self.assertFalse(any(e[0] == "enable" for e in robot.events))
            self.assert_cleaned(robot, disabled=False)

    def test_moving_feedback_blocks_mode_reset(self):
        self.left.velocity[3] = .1
        with self.assertRaisesRegex(TimeoutError, "持续静止"):
            self.run_script()
        self.assertFalse(any(e[0] == "motion" for e in self.left.events))
        self.assertFalse(any(e[0] == "enable" for e in self.right.events))

    def test_invalid_feedback_blocks_mode_reset(self):
        self.left.velocity[0] = float("nan")
        with self.assertRaisesRegex(RuntimeError, "反馈无效"):
            self.run_script()
        self.assertFalse(any(e[0] == "motion" for e in self.left.events))

    def test_right_enable_failure_closes_both_requested_arms(self):
        self.right.enable_error = True
        with self.assertRaisesRegex(RuntimeError, "右臂开启拖动"):
            self.run_script()
        self.assert_cleaned(self.left)
        self.assert_cleaned(self.right)
        self.assertNotIn("双臂拖动指令已接受", self.output.getvalue())

    def test_left_enable_failure_does_not_enable_right(self):
        self.left.enable_error = True
        with self.assertRaisesRegex(RuntimeError, "左臂开启拖动"):
            self.run_script()
        self.assert_cleaned(self.left)
        self.assert_cleaned(self.right, disabled=False)
        self.assertFalse(any(e[0] == "enable" for e in self.right.events))

    def test_disable_failure_still_powers_off_and_disconnects_both(self):
        self.left.disable_error = True
        with self.assertRaisesRegex(RuntimeError, "清理存在失败"):
            self.run_script()
        self.assert_cleaned(self.left)
        self.assert_cleaned(self.right)

    def test_leaving_manual_stops_both(self):
        self.clock.change_during_drag = lambda: setattr(self.right, "mode", "automatic")
        with self.assertRaisesRegex(RuntimeError, "拖动状态改变"):
            self.run_script()
        self.assert_cleaned(self.left)
        self.assert_cleaned(self.right)

    def test_estop_stops_both(self):
        self.clock.change_during_drag = lambda: setattr(self.left, "power", "estop")
        with self.assertRaisesRegex(RuntimeError, "拖动状态改变"):
            self.run_script()
        self.assert_cleaned(self.left)
        self.assert_cleaned(self.right)

    def test_idle_after_enable_is_not_reported_as_drag(self):
        self.left.result = "idle"
        with self.assertRaisesRegex(TimeoutError, "开启拖动后"):
            self.run_script()
        self.assert_cleaned(self.left)
        self.assert_cleaned(self.right)

    def test_right_connect_failure_cleans_up_left(self):
        self.right.connect_error = True
        with self.assertRaisesRegex(RuntimeError, "connect failure"):
            self.run_script()
        self.assert_cleaned(self.left, disabled=False)
        self.assertFalse(any(e[0] == "enable" for e in self.left.events))


if __name__ == "__main__":
    unittest.main()
