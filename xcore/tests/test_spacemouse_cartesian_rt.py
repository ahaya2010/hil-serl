"""离线测试：真实 SDK 只构造位姿数据、做数学转换；机器人和鼠标均为模拟对象。"""
import ast
import contextlib
import io
import math
from pathlib import Path
import sys
from threading import Event, Thread
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "example/spacemouse_cartesian_rt.py"
sys.path.insert(0, str(ROOT / "xcoresdk_python-v0.7.1.ar_6"))
from Release.linux import xCoreSDK_python as native  # 禁止实例化 native.ArRobot


class Clock:
    def __init__(self):
        self.now = 0.

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class Mouse:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


class Rt:
    def __init__(self, events):
        self.events = events
        self.fail_stop = False

    def automaticErrorRecovery(self, ec):
        self.events.append("recovery")
        ec["ec"] = 0

    def setFilterFrequency(self, *args):
        args[-1]["ec"] = 0

    def setEndEffectorFrame(self, matrix, ec):
        self.tcp = np.array(matrix).reshape(4, 4)
        ec["ec"] = 0

    def setControlLoopCar(self, callback):
        self.callback = callback
        self.events.append("cartesianCallback")

    def startMove(self, mode):
        self.events.append(("startMove", mode))

    def startLoop(self, blocking):
        self.events.append(("startLoop", blocking))
        self.first_command = list(self.callback().pos)

    def hasMotionError(self):
        return False

    def stopMove(self):
        self.events.append("stopMove")
        if self.fail_stop:
            raise RuntimeError("mock stop failure")

    def stopLoop(self):
        self.events.append("stopLoop")


class Robot:
    def __init__(self):
        self.events = []
        self.power = native.PowerState.off
        self.rt = Rt(self.events)
        self.tool = native.Toolset()
        self.tool.end = native.Frame([.03, -.02, .11, .2, -.1, .3])
        self.tool.ref = native.Frame([1., 2., 3., .4, .5, .6])
        self.base = [0.] * 6
        self.reference = native.CartesianPosition([.35, .12, .45, .4, -.5, .6])
        self.reference.elbow, self.reference.hasElbow = .3, True
        self.reference.confData = [1, -1, 1, -1, 1, -1, 1, 0]

    def connectToRobot(self, *args):
        self.events.append("connect")

    def operationState(self, ec):
        ec["ec"] = 0
        return native.OperationState.idle

    def jointVel(self, ec):
        ec["ec"] = 0
        return [0.] * 7

    def baseFrame(self, ec):
        ec["ec"] = 0
        return self.base

    def setOperateMode(self, mode, ec):
        self.events.append("automatic")
        ec["ec"] = 0

    def setMotionControlMode(self, mode, ec):
        self.events.append(("mode", mode))
        ec["ec"] = 0

    def getRtMotionController(self):
        return self.rt

    def clearServoAlarm(self, ec):
        self.events.append("clear")
        ec["ec"] = 0

    def setPowerState(self, on, ec):
        self.events.append(("power", on))
        self.power = native.PowerState.on if on else native.PowerState.off
        ec["ec"] = 0

    def powerState(self, ec):
        ec["ec"] = 0
        return self.power

    def toolset(self, ec):
        ec["ec"] = 0
        return self.tool

    def cartPosture(self, coordinate, ec):
        assert coordinate == native.CoordinateType.flangeInBase
        ec["ec"] = 0
        return self.reference

    def disconnectFromRobot(self, ec):
        self.events.append("disconnect")
        ec["ec"] = 0


class CartesianTests(unittest.TestCase):
    def setUp(self):
        self.robot, self.mouse, self.clock = Robot(), Mouse(), Clock()
        self.sdk = SimpleNamespace(ArRobot=lambda: self.robot, CartesianPosition=native.CartesianPosition,
                                   utility=native.utility, OperationState=native.OperationState,
                                   OperateMode=native.OperateMode, MotionControlMode=native.MotionControlMode,
                                   PowerState=native.PowerState, CoordinateType=native.CoordinateType,
                                   RtControllerMode=native.RtControllerMode)
        self.mouse_options = {}
        def open_mouse(**kwargs):
            self.mouse_options.update(kwargs)
            return self.mouse
        mouse_api = SimpleNamespace(open=open_mouse,
                                    AxisConvention=SimpleNamespace(ROS="forward_left_up"))
        self.ns = dict(sdk=self.sdk, pyspacemouse=mouse_api, np=np, math=math,
                       time=self.clock, Event=Event)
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
        # 固定测试速度，避免用户修改顶部速度时改变测试的物理量基准。
        self.ns.update(ROBOT_IP="ROKAE_HOST_UNSET", MAX_LINEAR_SPEED_M_S=(.03, .03, .03),
                       MAX_ANGULAR_SPEED_DEG_S=(10., 10., 10.))
        definitions = ast.Module(body=[n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))], type_ignores=[])
        exec(compile(definitions, str(SOURCE), "exec"), self.ns)
        self.c = self.ns["SpaceMouseCartesianController"]()
        with contextlib.redirect_stdout(io.StringIO()):
            self.c.connect_and_configure()
        self.c.running = True
        self.c._control_loop()  # 首帧

    def step(self, axes=(0.,)*6, elapsed=.001, fresh=True):
        self.clock.now += elapsed
        if fresh:
            self.c.sample = (axes, self.clock.now)
        return self.c._control_loop()

    def set_orientation(self, q):
        self.c.quaternion = np.asarray(q)
        self.c.home_quaternion = np.asarray(q)
        matrix = np.array(self.c.command.pos).reshape(4, 4)
        matrix[:3, :3] = self.ns["quat_matrix"](q)
        self.c.command.pos = matrix.ravel().tolist()

    def test_initial_tcp_uses_flange_and_tool_not_empty_pos_or_workpiece(self):
        r = self.robot.reference
        self.assertEqual(r.pos, [0.] * 16)  # 本地绑定的两个表示相互独立
        flange = np.array(native.utility.postureToTransArray(list(r.trans)+list(r.rpy))).reshape(4, 4)
        tcp = np.array(native.utility.postureToTransArray(list(self.robot.tool.end.trans)+list(self.robot.tool.end.rpy))).reshape(4, 4)
        np.testing.assert_allclose(self.robot.rt.tcp, tcp)
        np.testing.assert_allclose(np.array(self.c.command.pos).reshape(4, 4), flange @ tcp)
        self.assertEqual(self.c.command.elbow, r.elbow)
        self.assertEqual(self.c.command.hasElbow, r.hasElbow)
        self.assertEqual(self.c.command.confData, r.confData)

    def test_quaternion_math_matches_native_sdk_mixed_and_pi_rotations(self):
        samples = [[0.,0.,0.], [math.pi,0.,0.], [0.,0.,math.pi], [.4,-.7,1.2]]
        samples += np.random.default_rng(3).uniform(-math.pi, math.pi, (30,3)).tolist()
        for rpy in samples:
            q = native.utility.eulerToQuaternion(rpy)
            matrix = np.array(native.utility.postureToTransArray([0.,0.,0.,*rpy])).reshape(4,4)
            np.testing.assert_allclose(self.ns["quat_matrix"](q), matrix[:3,:3], atol=1e-12)

    def test_zero_input_holds_exact_last_target(self):
        self.step((1., 0., 0., 0., 0., 0.))
        before = list(self.c.command.pos)
        for _ in range(1000):
            self.step()
        self.assertEqual(self.c.command.pos, before)
        self.assertFalse(self.c.command.isFinished())

    def test_translation_is_metres_and_rotation_preserved(self):
        p, q = self.c.position.copy(), self.c.quaternion.copy()
        self.step((1.,0.,0.,0.,0.,0.))
        np.testing.assert_allclose(self.c.position-p, [.03*.001,0.,0.], atol=1e-15)
        np.testing.assert_allclose(self.c.quaternion, q, atol=1e-15)

    def test_base_and_tool_use_different_multiplication_order(self):
        initial = native.utility.eulerToQuaternion([0.,0.,math.pi/2])
        R = self.ns["quat_matrix"](initial)
        dR = np.array(native.utility.postureToTransArray([0.,0.,0.,math.radians(10)*.001,0.,0.])).reshape(4,4)[:3,:3]
        self.set_orientation(initial)
        p = self.c.position.copy()
        self.step((0.,0.,0.,1.,0.,0.))
        np.testing.assert_allclose(self.ns["quat_matrix"](self.c.quaternion), dR @ R, atol=1e-12)
        np.testing.assert_array_equal(self.c.position, p)  # 纯旋转围绕 TCP 自身，不绕基座转圈
        self.ns["CONTROL_FRAME"] = "tool"
        self.set_orientation(initial)
        self.step((0.,0.,0.,1.,0.,0.))
        np.testing.assert_allclose(self.ns["quat_matrix"](self.c.quaternion), R @ dR, atol=1e-12)

    def test_tool_translation_follows_current_tcp_axes(self):
        self.ns["CONTROL_FRAME"] = "tool"
        self.set_orientation(native.utility.eulerToQuaternion([0.,0.,math.pi/2]))
        p = self.c.position.copy()
        self.step((1.,0.,0.,0.,0.,0.))
        np.testing.assert_allclose(self.c.position-p, [0.,.03*.001,0.], atol=1e-15)

    def test_incremental_quaternion_stays_unit_across_pi(self):
        self.set_orientation(native.utility.eulerToQuaternion([0.,0.,math.pi-.01]))
        q0 = self.c.quaternion.copy()
        for _ in range(1000):
            previous = self.c.quaternion.copy()
            self.step((0.,0.,0.,0.,0.,1.))
            self.assertGreater(previous @ self.c.quaternion, .999)
        self.assertAlmostEqual(np.linalg.norm(self.c.quaternion), 1., places=12)
        delta = native.utility.eulerToQuaternion([0.,0.,math.radians(10.)])
        np.testing.assert_allclose(self.c.quaternion, self.ns["quat_multiply"](delta, q0), atol=1e-12)

    def test_deadzone_and_direction(self):
        before = list(self.c.command.pos)
        self.step((.07,-.08,0.,.03,0.,0.))
        self.assertEqual(self.c.command.pos, before)
        self.c.direction[0] = -1
        p = self.c.position.copy()
        self.step((1.,0.,0.,0.,0.,0.))
        self.assertLess(self.c.position[0], p[0])

    def test_stale_rotation_input_stops_at_last_target(self):
        before = list(self.c.command.pos)
        self.c.sample = ((0.,0.,0.,0.,0.,1.), -1.)
        self.step(fresh=False)
        self.assertTrue(self.c.command.isFinished())
        self.assertIn("失效", self.c.error)
        self.assertEqual(self.c.command.pos, before)

    def test_callback_delay_does_not_create_large_step(self):
        before = list(self.c.command.pos)
        self.step((1.,0.,0.,0.,0.,0.), elapsed=.1)
        self.assertTrue(self.c.command.isFinished())
        self.assertIn("回调间隔", self.c.error)
        self.assertEqual(self.c.command.pos, before)

    def test_nonfinite_input_stops(self):
        self.step((0.,0.,0.,float("nan"),0.,0.))
        self.assertTrue(self.c.command.isFinished())
        self.assertIn("输入无效", self.c.error)

    def test_translation_and_rotation_bounds_reject_new_pose(self):
        before = list(self.c.command.pos)
        self.ns["MAX_TRANSLATION_M"] = 1e-6
        self.step((1.,0.,0.,0.,0.,0.))
        self.assertIn("遥操作范围", self.c.error)
        self.assertEqual(self.c.command.pos, before)

    def test_rotation_bound_rejects_new_pose(self):
        before = list(self.c.command.pos)
        self.ns["MAX_ROTATION_DEG"] = .0001
        self.step((0.,0.,0.,0.,0.,1.))
        self.assertIn("遥操作范围", self.c.error)
        self.assertEqual(self.c.command.pos, before)

    def test_first_frame_does_not_move_even_when_mouse_is_displaced(self):
        self.c.first_frame = True
        before = list(self.c.command.pos)
        self.step((1.,1.,1.,1.,1.,1.))
        self.assertEqual(self.c.command.pos, before)

    def test_stop_failure_still_attempts_power_off_disconnect_and_mouse_close(self):
        self.c.active = True
        self.c.finished.set()
        self.robot.rt.fail_stop = True
        with self.assertRaisesRegex(RuntimeError, "mock stop failure"):
            self.c.stop()
        self.assertIn("stopLoop", self.robot.events)
        self.assertIn(("power", False), self.robot.events)
        self.assertEqual(self.robot.events[-1], "disconnect")
        self.assertTrue(self.mouse.closed)

    def test_stop_waits_for_callback_before_native_calls_and_powers_off_before_join(self):
        self.c.active = True
        self.robot.events.clear()

        def callback():
            while self.c.running:
                time.sleep(.001)
            command = self.c._control_loop()
            self.assertTrue(command.isFinished())

        original_stop = self.robot.rt.stopMove

        def stop_move():
            self.assertTrue(self.c.finished.is_set())
            original_stop()

        self.robot.rt.stopMove = stop_move
        thread = Thread(target=callback)
        thread.start()
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                self.c.stop()
        finally:
            self.c.running = False
            thread.join(timeout=1)
        self.assertFalse(thread.is_alive())
        self.assertEqual(self.robot.events, ["stopMove", ("power", False), "stopLoop",
                         ("mode", native.MotionControlMode.Idle), "disconnect"])
        self.assertTrue(self.mouse.closed)

    def test_missing_callback_has_bounded_wait_and_still_cleans_up(self):
        self.c.active = True
        self.c.finished = Mock(wait=Mock(return_value=False))
        with contextlib.redirect_stdout(io.StringIO()) as output:
            self.c.stop()
        self.c.finished.wait.assert_called_once_with(timeout=.5)
        self.assertIn("未观察到结束帧", output.getvalue())
        self.assertIn(("power", False), self.robot.events)
        self.assertIn("stopLoop", self.robot.events)
        self.assertTrue(self.mouse.closed)

    def test_fault_callback_also_signals_finished(self):
        self.step(elapsed=self.ns["MAX_CALLBACK_GAP"] + .001)
        self.assertTrue(self.c.finished.is_set())
        self.assertTrue(self.c.command.isFinished())

    def test_motion_error_defers_stoploop_until_cleanup(self):
        self.mouse.read = lambda: None
        self.robot.rt.hasMotionError = lambda: True
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, "实时运动错误"):
                self.c.start_control()
            self.assertNotIn("stopLoop", self.robot.events)
            self.c.finished.set()
            self.c.stop()
        self.assertLess(self.robot.events.index(("power", False)),
                        self.robot.events.index("stopLoop"))

    def test_cleanup_failure_does_not_skip_remaining_stages(self):
        for stage in ("power_off", "stopLoop", "idle"):
            with self.subTest(stage=stage):
                self.setUp()
                self.c.active = True
                self.c.finished.set()
                self.robot.events.clear()
                failure = Mock(side_effect=RuntimeError("injected " + stage))
                if stage == "power_off":
                    self.robot.setPowerState = failure
                elif stage == "stopLoop":
                    self.robot.rt.stopLoop = failure
                else:
                    self.robot.setMotionControlMode = failure
                with contextlib.redirect_stdout(io.StringIO()):
                    with self.assertRaisesRegex(RuntimeError, "injected " + stage):
                        self.c.stop()
                self.assertEqual(self.robot.events[-1], "disconnect")
                self.assertTrue(self.mouse.closed)
                if stage == "power_off":
                    self.assertIn("stopLoop", self.robot.events)
                    self.assertIn(("mode", native.MotionControlMode.Idle), self.robot.events)

    def test_keyboard_interrupt_in_main_reaches_complete_cleanup(self):
        self.c.active = True
        self.c.finished.set()
        self.c.connect_and_configure = lambda: None
        self.c.start_control = Mock(side_effect=KeyboardInterrupt)
        self.ns.update(__name__="__main__", CONTROL_ROBOT=True,
                       SpaceMouseCartesianController=lambda: self.c)
        main = ast.Module(body=[ast.parse(SOURCE.read_text()).body[-1]], type_ignores=[])
        with contextlib.redirect_stdout(io.StringIO()) as output:
            exec(compile(main, str(SOURCE), "exec"), self.ns)
        self.assertIn("收到 Ctrl+C", output.getvalue())
        self.assertIn("退出清理完成", output.getvalue())
        self.assertEqual(self.robot.events[-1], "disconnect")
        self.assertTrue(self.mouse.closed)

    def test_clear_and_recover_before_power_on(self):
        events = self.robot.events
        self.assertLess(events.index("clear"), events.index(("power", True)))
        self.assertLess(events.index("recovery"), events.index(("power", True)))

    def test_start_registers_cartesian_callback_and_continuous_background_loop(self):
        self.c.first_frame = True
        before = list(self.c.command.pos)
        self.mouse.read = lambda: setattr(self.c, "running", False)
        with contextlib.redirect_stdout(io.StringIO()):
            self.c.start_control()
        self.assertEqual(self.robot.events[-3:], ["cartesianCallback",
                         ("startMove", native.RtControllerMode.cartesianPosition), ("startLoop", False)])
        self.assertEqual(self.robot.rt.first_command, before)

    def test_mouse_uses_forward_left_up_and_does_not_remap_twice(self):
        self.assertEqual(self.mouse_options["axis_convention"], "forward_left_up")
        state = SimpleNamespace(x=.1, y=.2, z=.3, roll=.4, pitch=.5, yaw=.6)
        self.mouse_options["dof_callback"](state)
        self.assertEqual(self.c.sample, ((.1,.2,.3,.4,.5,.6), self.clock.now))

    def test_world_translation_for_both_reported_base_frames(self):
        # 每一列对应世界 +X(前)、+Y(左)、+Z(上)，表示该方向在基坐标中的分量。
        cases = [([0.]*6, np.eye(3)),
                 ([0.,0.,0.,math.pi/2,0.,0.], np.array([[1,0,0],[0,0,1],[0,-1,0]]))]
        for base, expected in cases:
            with self.subTest(base=base):
                self.robot.base = base
                with contextlib.redirect_stdout(io.StringIO()):
                    self.c.connect_and_configure()
                for axis in range(3):
                    before = self.c.position.copy()
                    u = [0.]*6
                    u[axis] = 1.
                    self.step(u)
                    np.testing.assert_allclose(self.c.position-before, expected[:,axis]*.03*.001, atol=1e-15)

    def test_world_rotation_uses_same_inverse_rotation_as_translation(self):
        self.robot.base = [0.,0.,0.,math.pi/2,0.,0.]
        with contextlib.redirect_stdout(io.StringIO()):
            self.c.connect_and_configure()
        before = self.ns["quat_matrix"](self.c.quaternion)
        position = self.c.position.copy()
        self.step((0.,0.,0.,0.,1.,0.))  # 世界 +Y → 右臂基坐标 -Z
        delta = native.utility.eulerToQuaternion([0.,0.,-math.radians(10.)*.001])
        np.testing.assert_allclose(self.ns["quat_matrix"](self.c.quaternion),
                                   self.ns["quat_matrix"](delta) @ before, atol=1e-12)
        np.testing.assert_array_equal(self.c.position, position)

    def test_base_translation_does_not_change_world_velocity(self):
        self.robot.base = [1.,2.,3.,math.pi/2,0.,0.]
        with contextlib.redirect_stdout(io.StringIO()):
            self.c.connect_and_configure()
        p = self.c.position.copy()
        self.step((0.,0.,1.,0.,0.,0.))
        np.testing.assert_allclose(self.c.position-p, [0.,.03*.001,0.], atol=1e-15)

    def test_base_mode_keeps_robot_axes_with_rotated_installation(self):
        self.ns["CONTROL_FRAME"] = "base"
        self.robot.base = [0.,0.,0.,math.pi/2,0.,0.]
        with contextlib.redirect_stdout(io.StringIO()):
            self.c.connect_and_configure()
        p = self.c.position.copy()
        self.step((0.,1.,0.,0.,0.,0.))
        np.testing.assert_allclose(self.c.position-p, [0.,.03*.001,0.], atol=1e-15)

    def test_invalid_base_frame_fails_before_power_on(self):
        self.robot.base = [0.,0.,0.,float("nan"),0.,0.]
        self.robot.events.clear()
        c = self.ns["SpaceMouseCartesianController"]()
        with self.assertRaisesRegex(ValueError, "baseFrame"):
            c.connect_and_configure()
        self.assertNotIn(("power", True), self.robot.events)

    def test_left_correction_matches_observed_physical_directions(self):
        self.ns["ROBOT_IP"] = "ROKAE_HOST_UNSET"
        self.robot.base = [0.] * 6  # 控制器报告全零，但实测基坐标 Y 向下、Z 向左。
        with contextlib.redirect_stdout(io.StringIO()):
            self.c.connect_and_configure()
        observed_base_to_world = np.array([[1,0,0],[0,0,1],[0,-1,0]])
        for axis in range(3):
            for sign in (-1., 1.):
                u = [0.] * 6
                u[axis] = sign
                p = self.c.position.copy()
                self.step(u)
                physical_displacement = observed_base_to_world @ (self.c.position-p)
                np.testing.assert_allclose(physical_displacement, np.array(u[:3])*.03*.001, atol=1e-15)
        self.assertEqual(self.robot.base, [0.] * 6)  # 替代值只在上位机生效

    def test_left_angular_velocity_uses_same_correction(self):
        self.ns["ROBOT_IP"] = "ROKAE_HOST_UNSET"
        with contextlib.redirect_stdout(io.StringIO()):
            self.c.connect_and_configure()
        before = self.ns["quat_matrix"](self.c.quaternion)
        p = self.c.position.copy()
        self.step((0.,0.,0.,0.,1.,0.))  # 世界绕 +Y → 左臂基坐标绕 +Z
        delta = native.utility.eulerToQuaternion([0.,0.,math.radians(10.)*.001])
        np.testing.assert_allclose(self.ns["quat_matrix"](self.c.quaternion),
                                   self.ns["quat_matrix"](delta) @ before, atol=1e-12)
        np.testing.assert_array_equal(self.c.position, p)

    def test_left_override_replaces_sdk_rotation_instead_of_accumulating(self):
        self.ns["ROBOT_IP"] = "ROKAE_HOST_UNSET"
        self.robot.base = [0.,0.,0.,-math.pi/2,0.,0.]
        with contextlib.redirect_stdout(io.StringIO()):
            self.c.connect_and_configure()
        np.testing.assert_allclose(self.c.world_to_base, [[1,0,0],[0,0,-1],[0,1,0]], atol=1e-12)

    def test_invalid_override_fails_before_power_on(self):
        self.ns["ROBOT_IP"] = "ROKAE_HOST_UNSET"
        self.ns["BASE_RPY_OVERRIDE_DEG"] = {"ROKAE_HOST_UNSET": (float("nan"),0.,0.)}
        self.robot.events.clear()
        c = self.ns["SpaceMouseCartesianController"]()
        with self.assertRaisesRegex(ValueError, "BASE_RPY_OVERRIDE_DEG"):
            c.connect_and_configure()
        self.assertNotIn(("power", True), self.robot.events)


if __name__ == "__main__":
    unittest.main()
