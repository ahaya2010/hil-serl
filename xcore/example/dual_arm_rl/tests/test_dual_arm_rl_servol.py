"""离线验证：SDK 只使用数据类型和坐标转换；ArRobot 全部替换为模拟对象。"""
import importlib.util
import multiprocessing as mp
from pathlib import Path
from queue import Queue, Empty
from types import SimpleNamespace
import threading
import time
import unittest
from unittest.mock import patch
import numpy as np

SOURCE = Path(__file__).resolve().parents[1] / "dual_arm_rl_servol.py"
SPEC = importlib.util.spec_from_file_location("rl_servol_demo", SOURCE)
demo = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(demo)  # 不调用 run()，不创建实际 ArRobot
native = demo.sdk


class Vector:
    def get(self):
        return self.value


class FakeRT:
    def __init__(self, robot):
        self.robot, self.sent, self.times = robot, [], []
        self.block_send = False
        self.fail_stop = False

    def automaticErrorRecovery(self, ec):
        self.robot.calls.append("recover")
        ec["ec"] = 0

    def setFilterFrequency(self, *args):
        args[-1]["ec"] = 0

    def setServoJoint(self, period, lookahead, gain, ec):
        self.robot.calls.append(("servo", period, lookahead, gain))
        ec["ec"] = 0

    def setEndEffectorFrame(self, frame, ec):
        ec["ec"] = 0

    def startMove(self, mode):
        self.robot.calls.append("start")

    def sendCommand(self, command):
        self.times.append(time.monotonic())
        self.sent.append(list(command.pos))
        if self.block_send and len(self.sent) == 2:
            time.sleep(.06)

    def hasMotionError(self):
        return False

    def stopMove(self):
        self.robot.calls.append("stop")
        if self.fail_stop:
            raise RuntimeError("模拟 stopMove 失败")

    def stopServoJoint(self):
        self.robot.calls.append("stop_servo")


class FakeRobot:
    def __init__(self, y):
        self.calls, self.power, self.receiving = [], native.PowerState.off, False
        self.rt = FakeRT(self)
        self.reference = native.CartesianPosition([.4, y, .3, 0., 0., 0.])
        self.tcp = list(native.utility.postureToTransArray([.4, y, .3, 0., 0., 0.]))

    def connectToRobot(self, ip, local):
        self.calls.append(("connect", ip))

    def operationState(self, ec):
        ec["ec"] = 0
        return native.OperationState.idle

    def jointVel(self, ec):
        ec["ec"] = 0
        return [0.]*7

    def clearServoAlarm(self, ec):
        self.calls.append("clear")
        ec["ec"] = 0

    def setOperateMode(self, mode, ec):
        ec["ec"] = 0

    def setMotionControlMode(self, mode, ec):
        self.calls.append(("mode", mode))
        ec["ec"] = 0

    def getRtMotionController(self):
        return self.rt

    def toolset(self, ec):
        ec["ec"] = 0
        return SimpleNamespace(end=native.Frame([0.]*6))

    def setPowerState(self, on, ec):
        self.calls.append(("power", on))
        self.power = native.PowerState.on if on else native.PowerState.off
        ec["ec"] = 0

    def powerState(self, ec):
        ec["ec"] = 0
        return self.power

    def cartPosture(self, kind, ec):
        ec["ec"] = 0
        return self.reference

    def startReceiveRobotState(self, interval, fields):
        self.receiving, self.last = True, time.monotonic()-.008

    def updateRobotState(self, timeout):
        if self.receiving and time.monotonic()-self.last >= .008:
            self.last = time.monotonic()
            return 296
        return 0

    def getStateData(self, field, data, size):
        data.value = self.tcp.copy() if size == 16 else [.01]*size
        return 0

    def stopReceiveRobotState(self):
        self.receiving = False

    def disconnectFromRobot(self, ec):
        self.calls.append("disconnect")
        ec["ec"] = 0


def offline_process(actions, states, errors, stop):
    """真实 spawn 进程/信箱，机器人接口仍全部为模拟对象。"""
    robots = iter((FakeRobot(.2), FakeRobot(-.2)))
    demo.sdk = SimpleNamespace(**{name: getattr(native, name) for name in
        ("OperationState", "PowerState", "OperateMode", "MotionControlMode", "RtControllerMode",
         "CoordinateType", "CartesianPosition", "utility")},
        ArRobot=lambda: next(robots), PyTypeVectorDouble=Vector)
    demo.MAX_SEND_LATE = .03
    demo.control_process(actions, states, errors, stop)


class MathTests(unittest.TestCase):
    def setUp(self):
        self.home = demo.pose([.4, .2, .3, 1., 0., 0., 0.])

    def test_default_has_no_hardware(self):
        with patch.object(demo, "RUN_ROBOT", False), patch.object(demo.sdk, "ArRobot", side_effect=AssertionError("不能连接实机")):
            demo.run()

    def test_invalid_pose_rejected(self):
        for value in ([0.]*7, [0.]*6, [0., 0., float("nan"), 1., 0., 0., 0.]):
            with self.assertRaises(ValueError):
                demo.pose(value)
        with self.assertRaises(ValueError):
            demo.pose([0., 0., 0., 1e308, 1e308, 0., 0.])

    def test_quaternion_normalized_and_matrix_matches_sdk(self):
        q = native.utility.eulerToQuaternion([.2, -.8, 1.1])
        p = demo.pose([.1, .2, .3, *(np.array(q)*3)])
        expected = native.utility.postureToTransArray([.1, .2, .3, .2, -.8, 1.1])
        np.testing.assert_allclose(demo.matrix(p), expected, atol=1e-12)

    def test_smoothing_speed_caps_and_convergence(self):
        target = demo.pose([.45, .23, .30, *native.utility.eulerToQuaternion([0., 0., .5])])
        previous = self.home
        for _ in range(120):
            current = demo.smooth(previous, target, .05)
            self.assertLessEqual(np.linalg.norm(current[:3]-previous[:3]), demo.MAX_LINEAR_SPEED*.05+1e-12)
            self.assertLessEqual(demo.rotation_distance(current, previous), demo.MAX_ANGULAR_SPEED*.05+1e-10)
            self.assertAlmostEqual(np.linalg.norm(current[3:]), 1.)
            previous = current
        np.testing.assert_allclose(current, target, atol=1e-8)

    def test_quaternion_sign_does_not_rotate(self):
        target = self.home.copy()
        target[3:] *= -1
        np.testing.assert_allclose(demo.smooth(self.home, target, .05), self.home)

    def test_pair_validation_is_atomic(self):
        initial = {"left": self.home, "right": self.home}
        action = {"seq": 1, "created_at": 10., "left": self.home, "right": [0.]*7}
        with self.assertRaises(ValueError):
            demo.accept_action(action, 0, initial, 10.01)
        np.testing.assert_allclose(initial["left"], self.home)

    def test_rejects_stale_sequence_and_timestamp_and_range(self):
        initial = {"left": self.home, "right": self.home}
        action = {"seq": 1, "created_at": 10., "left": self.home, "right": self.home}
        for now, seq in ((10.5, 0), (9.9, 0), (10.01, 1)):
            with self.assertRaises(RuntimeError):
                demo.accept_action(action, seq, initial, now)
        action["left"] = self.home + [1, 0, 0, 0, 0, 0, 0]
        with self.assertRaises(RuntimeError):
            demo.accept_action(action, 0, initial, 10.01)

    def test_mailbox_never_accumulates(self):
        channel = Queue(1)
        for i in range(10):
            demo.put_latest(channel, i)
        self.assertEqual(channel.get_nowait(), 9)
        self.assertTrue(channel.empty())

    def test_feedback_staleness_and_backlog(self):
        previous = {"received_at": 123.}
        robot = SimpleNamespace(updateRobotState=lambda timeout: 0)
        self.assertIs(demo.feedback(robot, previous), previous)
        robot.updateRobotState = lambda timeout: 296
        with self.assertRaisesRegex(RuntimeError, "积压"):
            demo.feedback(robot, previous)

    def test_feedback_invalid_matrix_rejected(self):
        robot = FakeRobot(.2)
        robot.tcp = [0.]*16
        robot.startReceiveRobotState(None, None)
        with patch.object(demo, "sdk", SimpleNamespace(PyTypeVectorDouble=Vector)):
            with self.assertRaisesRegex(RuntimeError, "齐次矩阵"):
                demo.feedback(robot)


class ControlTests(unittest.TestCase):
    def test_busy_right_arm_is_not_powered_off_by_cleanup(self):
        left, right = FakeRobot(.2), FakeRobot(-.2)
        def busy(ec):
            ec["ec"] = 0
            return native.OperationState.rtControlling
        right.operationState = busy
        robots = iter((left, right))
        fake = SimpleNamespace(ArRobot=lambda: next(robots), OperationState=native.OperationState)
        errors = Queue()
        with patch.object(demo, "sdk", fake), patch.object(demo.signal, "signal"):
            demo.control_process(Queue(1), Queue(1), errors, threading.Event())
        self.assertIn("请先停止其他程序", errors.get_nowait()["failure"])
        for robot in (left, right):
            self.assertIn("disconnect", robot.calls)
            self.assertNotIn(("power", False), robot.calls)
            self.assertNotIn(("power", True), robot.calls)

    def test_spawn_process_mailboxes(self):
        ctx = mp.get_context("spawn")
        actions, states, errors, stop = ctx.Queue(1), ctx.Queue(1), ctx.Queue(), ctx.Event()
        worker = ctx.Process(target=offline_process, args=(actions, states, errors, stop))
        worker.start()
        observed = []
        try:
            state = states.get(timeout=5)
            for seq in range(7):
                demo.put_latest(actions, {"seq": seq, "created_at": time.monotonic(),
                                          "left": state["initial"]["left"], "right": state["initial"]["right"]})
                time.sleep(.045 if seq % 2 else .055)
                state = states.get(timeout=1)
                observed.append(state["timing"]["sent_seq"])
        finally:
            stop.set()
            worker.join(timeout=3)
        self.assertFalse(worker.is_alive())
        self.assertEqual(worker.exitcode, 0)
        with self.assertRaises(Empty):
            errors.get(timeout=.1)
        self.assertGreater(max(observed), 2)
        for channel in (actions, states, errors):
            channel.close()
            channel.join_thread()

    def exercise(self, kind):
        left, right = FakeRobot(.2), FakeRobot(-.2)
        if kind == "blocking":
            left.rt.block_send = True
        if kind == "cleanup":
            left.rt.fail_stop = True
        robots = iter((left, right))
        fake = SimpleNamespace(**{name: getattr(native, name) for name in
            ("OperationState", "PowerState", "OperateMode", "MotionControlMode", "RtControllerMode",
             "CoordinateType", "CartesianPosition", "utility")},
            ArRobot=lambda: next(robots), PyTypeVectorDouble=Vector)
        actions, states, errors, stop = Queue(1), Queue(1), Queue(), threading.Event()
        with patch.object(demo, "sdk", fake), patch.object(demo.signal, "signal"), patch.object(demo, "MAX_SEND_LATE", .03):
            worker = threading.Thread(target=demo.control_process, args=(actions, states, errors, stop))
            worker.start()
            try:
                state = states.get(timeout=2)
                seq = 0
                end = time.monotonic()+.38
                while not stop.is_set() and time.monotonic() < end:
                    left_goal = state["initial"]["left"]+[.04, 0, 0, 0, 0, 0, 0]
                    right_goal = state["initial"]["right"]+[0, .04, 0, 0, 0, 0, 0]
                    if kind != "timeout" or seq == 0:
                        demo.put_latest(actions, {"seq": seq, "created_at": time.monotonic(),
                                                  "left": left_goal, "right": right_goal})
                    seq += 1
                    time.sleep((.03, .07, .04, .06)[seq % 4])  # 模型周期抖动
                try:
                    state = states.get_nowait()
                except Empty:
                    pass
            finally:
                stop.set()
                worker.join(timeout=2)
                self.assertFalse(worker.is_alive())
        for robot in (left, right):
            self.assertIn("stop", robot.calls)
            self.assertIn("stop_servo", robot.calls)
            self.assertIn(("power", False), robot.calls)
            self.assertIn("disconnect", robot.calls)
            self.assertLess(robot.calls.index("clear"), robot.calls.index(("power", True)))
        return left, right, errors, state

    def test_jittered_actions_drive_both_with_independent_targets(self):
        left, right, errors, state = self.exercise("normal")
        self.assertTrue(errors.empty())
        self.assertGreater(len(left.rt.sent), 4)
        self.assertEqual(len(left.rt.sent), len(right.rt.sent))
        np.testing.assert_allclose(left.rt.sent[0], left.tcp)
        np.testing.assert_allclose(right.rt.sent[0], right.tcp)
        self.assertGreater(left.rt.sent[-1][3], left.tcp[3])
        self.assertGreater(right.rt.sent[-1][7], right.tcp[7])
        self.assertTrue(np.all(np.diff(left.rt.times) >= 1/demo.SEND_HZ-.002))
        self.assertEqual(len(state["left"]["q"]), 7)
        self.assertEqual(len(state["right"]["tcp_pose"]), 7)
        self.assertIn("left_period_ms", state["timing"])
        self.assertGreater(state["command"]["left"][0], state["left"]["tcp_pose"][0])

    def test_blocked_left_send_does_not_catch_up_right(self):
        left, right, errors, _ = self.exercise("blocking")
        self.assertEqual(len(left.rt.sent), 2)
        self.assertEqual(len(right.rt.sent), 1)
        self.assertIn("左臂 SDK 发送超时", errors.get_nowait()["failure"])

    def test_stale_action_stops_both(self):
        _, _, errors, _ = self.exercise("timeout")
        self.assertIn("action 中断超时", errors.get_nowait()["failure"])

    def test_failed_stop_still_powers_off_and_disconnects_both(self):
        _, _, errors, _ = self.exercise("cleanup")
        self.assertIn("模拟 stopMove 失败", errors.get_nowait()["cleanup"][0])


if __name__ == "__main__":
    unittest.main()
