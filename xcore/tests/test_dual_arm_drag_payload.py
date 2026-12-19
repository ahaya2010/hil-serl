"""离线模拟负载拖动：不导入真实 SDK，不连接机器人。"""
import ast
import contextlib
import copy
import io
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

from test_dual_arm_drag_sdk import Clock, Robot as DragRobot


SOURCE = Path(__file__).resolve().parents[1] / "example/dual_arm_drag_payload.py"


class Limits:
    def content(self):
        return self.values


def load(mass, cog, inertia):
    return SimpleNamespace(mass=mass, cog=cog, inertia=inertia)


def log(timestamp="new", identifier=41464):
    return SimpleNamespace(timestamp=timestamp, id=identifier, content="拒绝拖动", repair="检查限位")


class Robot(DragRobot):
    def __init__(self):
        super().__init__()
        self.q = [0.] * 7
        self.limits = [[-math.pi, math.pi] for _ in range(7)]
        self.limits_enabled = True
        self.limit_error = self.log_error = False
        self.logs = []
        self.logs_on_enable = []
        frame = SimpleNamespace(trans=[0.] * 3, rpy=[0.] * 3)
        self.tool = SimpleNamespace(load=load(1., [0.] * 3, [0.] * 3), end=frame, ref=frame)

    def jointPos(self, ec):
        ec["ec"] = 0
        return self.q.copy()

    def getSoftLimit(self, limits, ec):
        ec["ec"] = -1 if self.limit_error else 0
        limits.values = copy.deepcopy(self.limits)
        self.events.append(("limits",))
        return self.limits_enabled

    def toolset(self, ec):
        ec["ec"] = 0
        return copy.deepcopy(self.tool)

    def setToolset(self, tool, ec):
        ec["ec"] = 0
        self.tool = copy.deepcopy(tool)
        self.events.append(("tool",))

    def baseFrame(self, ec):
        ec["ec"] = 0
        return [0.] * 6

    def queryControllerLog(self, count, level, ec):
        ec["ec"] = -1 if self.log_error else 0
        return self.logs.copy()

    def enableDrag(self, *args):
        super().enableDrag(*args)
        self.logs.extend(self.logs_on_enable)


class PayloadTests(unittest.TestCase):
    def setUp(self):
        self.left, self.right = Robot(), Robot()
        self.clock = Clock((self.left, self.right))
        robots = iter((self.left, self.right))
        sdk = SimpleNamespace(
            ArRobot=lambda: next(robots), Load=load, PyTypeVectorArrayDouble2=Limits,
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
        self.ns["DRAG_DIAGNOSTICS"] = False
        self.output = io.StringIO()

    def run_script(self):
        with contextlib.redirect_stdout(self.output), contextlib.redirect_stderr(self.output):
            self.ns["run"]()

    def assert_cleaned(self):
        for robot in (self.left, self.right):
            self.assertEqual(robot.power, "off")
            self.assertEqual(robot.events[-1], ("disconnect",))
            self.assertNotIn(("power", True), robot.events)

    def assert_no_drag(self):
        for robot in (self.left, self.right):
            self.assertFalse(any(e[0] == "enable" for e in robot.events))
        self.assert_cleaned()

    def test_valid_limits_preserve_load_and_cleanup(self):
        self.run_script()
        for robot in (self.left, self.right):
            self.assertIn(("enable", 0, 2, False), robot.events)
            self.assertLess(robot.events.index(("limits",)), robot.events.index(("tool",)))
        self.assertEqual(self.left.tool.load.mass, self.ns["LEFT_MASS_KG"])
        self.assertEqual(self.left.tool.load.cog, self.ns["LEFT_COG_M"])
        self.assertIn("宽度=360.00°", self.output.getvalue())
        self.assert_cleaned()

    def test_narrow_range_blocks_both_arms(self):
        self.left.limits[2] = [-math.radians(12), math.radians(12)]
        with self.assertRaisesRegex(RuntimeError, "左臂 J3 限位范围不足 25"):
            self.run_script()
        self.assert_no_drag()

    def test_exact_25_degree_range_is_accepted(self):
        self.left.limits[0] = [-math.radians(12.5), math.radians(12.5)]
        self.run_script()
        self.assertIn(("enable", 0, 2, False), self.left.events)

    def test_right_near_lower_limit_blocks_both(self):
        self.right.q[5] = -math.pi + math.radians(5)
        with self.assertRaisesRegex(RuntimeError, "右臂 J6 靠近或超出下限"):
            self.run_script()
        self.assert_no_drag()

    def test_outside_upper_limit_blocks_both(self):
        self.left.q[1] = math.pi + .1
        with self.assertRaisesRegex(RuntimeError, "J2 靠近或超出上限"):
            self.run_script()
        self.assert_no_drag()

    def test_disabled_limits_not_treated_as_active(self):
        self.left.limits_enabled = False
        with self.assertRaisesRegex(RuntimeError, "软限位未启用"):
            self.run_script()
        self.assert_no_drag()

    def test_bad_feedback_blocks_start(self):
        for bad in ([], [[0., 0.]] * 7, [[0., float("nan")]] * 7):
            with self.subTest(bad=bad):
                self.setUp()
                self.left.limits = bad
                with self.assertRaisesRegex(RuntimeError, "反馈无效"):
                    self.run_script()
                self.assert_no_drag()

    def test_position_nan_blocks_start(self):
        self.left.q[0] = float("nan")
        with self.assertRaisesRegex(RuntimeError, "反馈无效"):
            self.run_script()
        self.assert_no_drag()

    def test_limit_read_error_blocks_start(self):
        self.left.limit_error = True
        with self.assertRaisesRegex(RuntimeError, "读取软限位"):
            self.run_script()
        self.assert_no_drag()

    def test_historical_41464_does_not_block_start(self):
        self.left.logs = [log("old")]
        self.run_script()
        self.assertIn(("enable", 0, 2, False), self.left.events)
        self.assert_cleaned()

    def test_new_41464_stops_both_even_when_diagnostics_disabled(self):
        self.left.logs = [log("old")]
        self.left.logs_on_enable = [log()]
        with self.assertRaisesRegex(RuntimeError, "本次拖动被关节限位拒绝"):
            self.run_script()
        for robot in (self.left, self.right):
            self.assertIn(("disable",), robot.events)
        self.assertEqual(sum(e[0] == "limits" for e in self.left.events), 2)
        self.assert_cleaned()

    def test_runtime_log_failure_stops_both(self):
        self.clock.change_during_drag = lambda: setattr(self.right, "log_error", True)
        with self.assertRaisesRegex(RuntimeError, "无法监控拖动拒绝日志"):
            self.run_script()
        self.assert_cleaned()

    def test_baseline_failure_prevents_enable(self):
        self.right.log_error = True
        with self.assertRaisesRegex(RuntimeError, "无法监控拖动拒绝日志"):
            self.run_script()
        self.assert_no_drag()

    def test_seen_history_not_new_when_it_reappears(self):
        cache = {}
        with contextlib.redirect_stdout(self.output):
            self.left.logs = [log("old")]
            self.ns["report_drag_logs"](self.left, "左臂", cache, strict=True)
            self.left.logs = []
            self.ns["report_drag_logs"](self.left, "左臂", cache, strict=True)
            self.left.logs = [log("old")]
            self.ns["check_drag_logs"](self.left, "左臂", cache)
        self.assertNotIn("limit_failure", cache)


if __name__ == "__main__":
    unittest.main()
