"""J5 单轴恢复及拖动衔接的离线测试；只执行 AST 函数，不加载真实 SDK。"""
import ast
import contextlib
import io
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import test_dual_arm_drag_payload as payload_tests


SOURCE = Path(__file__).resolve().parents[1] / "example/recover_left_j5_drag.py"


class Robot(payload_tests.Robot):
    def __init__(self):
        super().__init__()
        self.q[4] = math.radians(178)
        self.limits[4] = list(map(math.radians, (-178, 178)))
        self.jog_failure = self.stop_failure = self.stalled = self.reverse = False
        self.other_movement = self.interrupt = self.stop_drift = False

    def moveReset(self, ec):
        ec["ec"] = 0
        self.events.append(("reset",))

    def startJog(self, space, rate, step, index, direction, ec):
        assert self.mode == "manual" and self.power == "on" and self.state == "idle"
        self.events.append(("jog", space, rate, step, index, direction))
        ec["ec"] = -1 if self.jog_failure else 0
        self.state = "jog"
        if self.interrupt:
            raise KeyboardInterrupt()
        if not self.jog_failure and not self.stalled:
            self.q[index] += math.radians(step) * (1 if self.reverse else -1)
        if self.other_movement:
            self.q[0] += math.radians(.5)

    def stop(self, ec):
        self.events.append(("stop",))
        ec["ec"] = -1 if self.stop_failure else 0
        self.state = "idle"
        if self.stop_drift:
            self.q[4] += math.radians(.5)


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        # 沿用负载脚本的真实函数 + 模拟 SDK；无真实 SDK import。
        fixture = payload_tests.PayloadTests()
        fixture.setUp()
        self.robot = Robot()
        sdk = fixture.ns["sdk"]
        sdk.ArRobot = Mock(return_value=self.robot)
        sdk.JogOptSpace = SimpleNamespace(jointSpace="joint")
        sdk.OperationState.jog, sdk.OperationState.jogging = "jog", "jogging"
        self.drag = SimpleNamespace(**fixture.ns)
        self.drag.run = Mock()
        self.commands = iter([""] * 30)
        self.ns = dict(drag=self.drag, sdk=sdk, math=math, sys=sys,
                       time=fixture.clock, input=lambda prompt: next(self.commands))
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

    def assert_stopped(self):
        self.assertEqual(self.robot.power, "off")
        self.assertEqual(self.robot.events[-1], ("disconnect",))
        self.assertIn(("stop",), self.robot.events)

    def assert_no_jog(self):
        self.assertFalse(any(e[0] == "jog" for e in self.robot.events))
        self.assertNotIn(("power", True), self.robot.events)
        self.drag.run.assert_not_called()

    def test_fifteen_negative_one_degree_steps_then_drag(self):
        self.drag.run.side_effect = lambda: self.assert_stopped()
        self.run_script()
        jogs = [e for e in self.robot.events if e[0] == "jog"]
        self.assertEqual(len(jogs), 15)
        for _, space, rate, step, index, direction in jogs:
            self.assertEqual((space, rate, index, direction), ("joint", .01, 4, False))
            self.assertAlmostEqual(step, 1.)
        self.assertAlmostEqual(math.degrees(self.robot.q[4]), 163.)
        self.assertEqual(self.robot.q[:4] + self.robot.q[5:], [0.] * 6)
        self.assertEqual(self.robot.limits[4], list(map(math.radians, (-178, 178))))
        self.drag.sdk.ArRobot.assert_called_once()
        self.drag.run.assert_called_once()
        self.assertFalse(self.drag.FREE_DRAG)
        self.assertEqual(self.robot.tool.load.mass, self.drag.LEFT_MASS_KG)
        self.assert_stopped()

    def test_each_input_happens_with_power_off_and_previous_jog_stopped(self):
        def command(prompt):
            self.assertEqual((self.robot.power, self.robot.state), ("off", "idle"))
            return ""
        self.ns["input"] = command
        self.run_script()

    def test_quit_without_motion_does_not_enter_drag(self):
        self.commands = iter(["q"])
        self.run_script()
        self.assert_no_jog()
        self.assert_stopped()

    def test_unknown_input_does_not_move(self):
        self.commands = iter(["yes", "q"])
        self.run_script()
        self.assert_no_jog()

    def test_quit_after_one_step_does_not_enter_drag(self):
        self.commands = iter(["", "q"])
        self.run_script()
        self.assertAlmostEqual(math.degrees(self.robot.q[4]), 177.)
        self.drag.run.assert_not_called()
        self.assert_stopped()

    def test_rejected_jog_stops_and_does_not_retry(self):
        self.robot.jog_failure = True
        with self.assertRaisesRegex(RuntimeError, "向内 Jog"):
            self.run_script()
        self.assertEqual(sum(e[0] == "jog" for e in self.robot.events), 1)
        self.drag.run.assert_not_called()
        self.assert_stopped()

    def test_stalled_jog_times_out(self):
        self.robot.stalled = True
        with self.assertRaisesRegex(TimeoutError, "未在限定时间"):
            self.run_script()
        self.drag.run.assert_not_called()
        self.assert_stopped()

    def test_wrong_direction_stops(self):
        self.robot.reverse = True
        with self.assertRaisesRegex(RuntimeError, "向上限方向运动"):
            self.run_script()
        self.assert_stopped()
        self.drag.run.assert_not_called()

    def test_other_axis_motion_stops(self):
        self.robot.other_movement = True
        with self.assertRaisesRegex(RuntimeError, "J1 意外变化"):
            self.run_script()
        self.assert_stopped()
        self.drag.run.assert_not_called()

    def test_position_drift_while_waiting_prevents_jog(self):
        def command(prompt):
            self.robot.q[4] += .01
            return ""
        self.ns["input"] = command
        with self.assertRaisesRegex(RuntimeError, "等待输入期间关节位置改变"):
            self.run_script()
        self.assert_no_jog()

    def test_limit_changes_prevent_jog(self):
        def command(prompt):
            self.robot.limits[4][1] += .01
            return ""
        self.ns["input"] = command
        with self.assertRaisesRegex(RuntimeError, "限位配置改变"):
            self.run_script()
        self.assert_no_jog()

    def test_large_excess_prevents_jog(self):
        self.robot.q[4] = math.radians(179)
        with self.assertRaisesRegex(RuntimeError, "超出此脚本处理范围"):
            self.run_script()
        self.assert_no_jog()

    def test_other_axis_near_limit_prevents_jog(self):
        self.robot.q[1] = math.pi
        with self.assertRaisesRegex(RuntimeError, "J2 也靠近或超出限位"):
            self.run_script()
        self.assert_no_jog()

    def test_disabled_limits_prevent_jog(self):
        self.robot.limits_enabled = False
        with self.assertRaisesRegex(RuntimeError, "软限位未启用"):
            self.run_script()
        self.assert_no_jog()

    def test_interrupt_during_jog_stops_without_drag(self):
        self.robot.interrupt = True
        self.run_script()
        self.assert_stopped()
        self.drag.run.assert_not_called()

    def test_eof_stops_without_drag(self):
        self.ns["input"] = Mock(side_effect=EOFError)
        self.run_script()
        self.assert_no_jog()
        self.assert_stopped()

    def test_stop_failure_still_powers_off_and_never_drags(self):
        self.robot.stop_failure = True
        with self.assertRaisesRegex(RuntimeError, "点动退出失败"):
            self.run_script()
        self.assert_stopped()
        self.drag.run.assert_not_called()

    def test_post_stop_drift_is_not_accepted(self):
        self.robot.stop_drift = True
        with self.assertRaisesRegex(RuntimeError, "未保持本步目标"):
            self.run_script()
        self.assert_stopped()
        self.drag.run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
