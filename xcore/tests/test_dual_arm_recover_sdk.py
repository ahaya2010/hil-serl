"""模拟 SDK 和时钟；不导入真实 SDK，不连接任何机器人。"""
import ast
import contextlib
import io
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

SOURCE = Path(__file__).resolve().parents[1] / "example/dual_arm_recover_sdk.py"


class Clock:
    def __init__(self):
        self.now = 0.

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class Robot:
    def __init__(self):
        self.events = []
        self.power, self.mode, self.operation, self.motion = "on", "automatic", "rt", "rt"
        self.velocity = [0.] * 7
        self.fail = None
        self.ignore_off = self.ignore_idle = False
        self.alarm = False

    def record(self, event, ec=None):
        self.events.append(event)
        if self.fail == event[0]:
            raise RuntimeError(f"mock {event[0]} failure")
        if self.fail == "interrupt" and event[0] == "clear":
            raise KeyboardInterrupt()
        if ec is not None:
            ec["ec"] = 0

    def connectToRobot(self, ip, local):
        self.record(("connect", ip, local))

    def powerState(self, ec):
        ec["ec"] = 0
        return self.power

    def jointVel(self, ec):
        ec["ec"] = 0
        return self.velocity.copy()

    def operationState(self, ec):
        ec["ec"] = 0
        return self.operation

    def operateMode(self, ec):
        ec["ec"] = 0
        return self.mode

    def disableDrag(self, ec):
        self.record(("disableDrag",), ec)
        self.operation = "idle"

    def setPowerState(self, on, ec):
        assert not on, "恢复脚本不应请求上使能"
        self.record(("power", on), ec)
        if not self.ignore_off:
            self.power = "off"

    def setMotionControlMode(self, mode, ec):
        assert self.power == "off"
        assert all(math.isfinite(v) and abs(v) <= .01 for v in self.velocity)
        self.record(("motion", mode), ec)
        self.motion = mode
        if not self.ignore_idle:
            self.operation = "error" if self.alarm else ("rt" if mode == "rt" else "idle")

    def setOperateMode(self, mode, ec):
        self.record(("mode", mode), ec)
        self.mode = mode

    def clearServoAlarm(self, ec):
        self.record(("clear",), ec)
        if self.fail == "clear_code":
            ec["ec"] = -1
        else:
            self.alarm = False

    def moveReset(self, ec):
        assert self.motion == "nrt" and self.mode == "manual" and self.power == "off"
        self.record(("reset",), ec)

    def getRtMotionController(self):
        assert self.motion == "rt"
        self.record(("getRt",))
        return self

    def automaticErrorRecovery(self, ec):
        assert self.motion == "rt" and self.mode == "automatic" and self.power == "off"
        self.record(("recovery",), ec)

    def disconnectFromRobot(self, ec):
        self.record(("disconnect",), ec)


class RecoverTests(unittest.TestCase):
    def setUp(self):
        self.left, self.right = Robot(), Robot()
        robots = iter((self.left, self.right))
        sdk = SimpleNamespace(ArRobot=lambda: next(robots),
                              PowerState=SimpleNamespace(off="off"),
                              OperateMode=SimpleNamespace(manual="manual", automatic="automatic"),
                              OperationState=SimpleNamespace(idle="idle", drag="drag"),
                              MotionControlMode=SimpleNamespace(Idle="idle", NrtCommandMode="nrt", RtCommandMode="rt"))
        self.ns = dict(sdk=sdk, time=Clock(), math=math, sys=sys)
        tree = ast.parse(SOURCE.read_text())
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

    def assert_restored(self, robot):
        self.assertEqual((robot.power, robot.mode, robot.operation), ("off", "manual", "idle"))
        self.assertEqual(robot.events[-1], ("disconnect",))
        self.assertIn(("clear",), robot.events)
        self.assertIn(("reset",), robot.events)

    def test_residual_rt_recovers_both_without_starting_motion_or_drag(self):
        self.run_script()
        for robot in (self.left, self.right):
            self.assert_restored(robot)
            self.assertNotIn(("recovery",), robot.events)
            self.assertNotIn(("disableDrag",), robot.events)  # 不把 rtControlling 当普通拖动
            self.assertLess(robot.events.index(("power", False)), robot.events.index(("clear",)))
            self.assertLess(robot.events.index(("motion", "idle")), robot.events.index(("reset",)))
        self.assertIn("双臂恢复流程完成", self.output.getvalue())

    def test_fault_state_is_cleared_before_idle_wait(self):
        self.left.operation, self.left.alarm = "error", True
        self.run_script()
        self.assert_restored(self.left)
        self.assertLess(self.left.events.index(("clear",)), self.left.events.index(("motion", "idle")))

    def test_plain_drag_is_disabled(self):
        self.left.operation = "drag"
        self.run_script()
        self.assert_restored(self.left)
        self.assertLess(self.left.events.index(("disableDrag",)), self.left.events.index(("power", False)))

    def test_clear_error_code_still_cleans_left_and_recovers_right(self):
        self.left.fail = "clear_code"
        with self.assertRaisesRegex(RuntimeError, "左臂.*清除伺服报警"):
            self.run_script()
        self.assertEqual(self.left.events[-1], ("disconnect",))
        self.assertNotIn(("reset",), self.left.events)
        self.assertNotIn("左臂 恢复流程成功", self.output.getvalue())
        self.assert_restored(self.right)

    def test_persistent_rt_is_not_reported_as_recovered(self):
        self.left.ignore_idle = True
        with self.assertRaisesRegex(RuntimeError, "退出旧模式"):
            self.run_script()
        self.assertNotIn(("reset",), self.left.events)
        self.assertEqual(self.left.events[-1], ("disconnect",))
        self.assert_restored(self.right)

    def test_movement_blocks_mode_reset_and_other_arm_still_recovers(self):
        self.left.velocity[0] = .1
        with self.assertRaisesRegex(RuntimeError, "持续静止"):
            self.run_script()
        self.assertFalse(any(e[0] == "motion" for e in self.left.events))
        self.assertEqual(self.left.events[-1], ("disconnect",))
        self.assert_restored(self.right)

    def test_invalid_feedback_blocks_reset(self):
        self.left.velocity[2] = float("nan")
        with self.assertRaisesRegex(RuntimeError, "反馈无效"):
            self.run_script()
        self.assertFalse(any(e[0] == "motion" for e in self.left.events))
        self.assert_restored(self.right)

    def test_power_off_failure_blocks_reset(self):
        self.left.ignore_off = True
        with self.assertRaisesRegex(RuntimeError, "持续静止"):
            self.run_script()
        self.assertFalse(any(e[0] == "motion" for e in self.left.events))
        self.assert_restored(self.right)

    def test_optional_rt_recovery_finishes_manual_off_idle(self):
        self.ns["RECOVER_RT_ERRORS"] = True
        self.run_script()
        for robot in (self.left, self.right):
            self.assertIn(("recovery",), robot.events)
            self.assert_restored(robot)
            self.assertLess(robot.events.index(("motion", "rt")), robot.events.index(("recovery",)))

    def test_rt_recovery_failure_does_not_leave_rt_mode_or_skip_right(self):
        self.ns["RECOVER_RT_ERRORS"] = True
        self.left.fail = "recovery"
        with self.assertRaisesRegex(RuntimeError, "recovery failure"):
            self.run_script()
        self.assert_restored(self.left)
        self.assert_restored(self.right)
        self.assertNotIn("左臂 恢复流程成功", self.output.getvalue())

    def test_drag_disable_failure_still_requests_power_off_and_disconnect(self):
        self.left.operation, self.left.fail = "drag", "disableDrag"
        with self.assertRaisesRegex(RuntimeError, "disableDrag failure"):
            self.run_script()
        self.assertIn(("power", False), self.left.events)
        self.assertEqual(self.left.events[-1], ("disconnect",))
        self.assert_restored(self.right)

    def test_disconnect_failure_is_not_reported_as_success(self):
        self.left.fail = "disconnect"
        with self.assertRaisesRegex(RuntimeError, "disconnect failure"):
            self.run_script()
        self.assertNotIn("左臂 恢复流程成功", self.output.getvalue())
        self.assert_restored(self.right)

    def test_right_connection_failure_does_not_undo_left_recovery(self):
        self.right.fail = "connect"
        with self.assertRaisesRegex(RuntimeError, "connect failure"):
            self.run_script()
        self.assert_restored(self.left)
        self.assertEqual(len(self.right.events), 1)

    def test_interrupt_cleans_current_arm_and_does_not_start_next(self):
        self.left.fail = "interrupt"
        with self.assertRaises(KeyboardInterrupt):
            self.run_script()
        self.assertEqual((self.left.power, self.left.mode, self.left.operation), ("off", "manual", "idle"))
        self.assertEqual(self.left.events[-1], ("disconnect",))
        self.assertEqual(self.right.events, [])


if __name__ == "__main__":
    unittest.main()
