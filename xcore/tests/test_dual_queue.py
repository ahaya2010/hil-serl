"""队列往返：不得把尚未启动的初始姿态误判为完成。全程使用模拟 SDK。"""
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

from scripts import dual_arm_trajectory as api
from examples import demo_dual_arm_motion as demo
from test_dual_arm_trajectory import FakeRobot, FakeSDK


class QueueRobot(FakeRobot):
    def __init__(self, sdk):
        super().__init__(sdk)
        self.q = [0.1] * 7
        self.events = 0
        self.commands = []
        self.batch_id = f'batch-{self.index}'

    def __getattr__(self, name):
        original = super().__getattr__(name)
        if name not in ('moveAppend', 'moveStart', 'queryEventInfo', 'adjustSpeedOnline', 'getAcceleration'):
            return original
        def method(*args):
            self.sdk.log.append((self.index, name))
            ec = args[-1]
            ec['ec'] = 0
            if (self.index, name) in self.sdk.failures:
                ec['ec'] = 99
                return
            if name == 'adjustSpeedOnline':
                if self.power != 'off':
                    raise AssertionError('倍率必须在上电前设置')
                self.sdk.speed_scales[self.index] = args[0]
            elif name == 'getAcceleration':
                args[0].number = 0.2 if self.index == 0 else 1.0
                args[1].number = 1.0
            elif name == 'moveAppend':
                self.commands = args[0]
                args[1].text = self.batch_id
            elif name == 'queryEventInfo':
                self.events += 1
                # 前两次仍在起始姿态，idle；没有最终事件，不可提早完成。
                if self.events <= 2:
                    return {}
                if self.sdk.never_finish:
                    return {'cmdID': 'old-batch', 'wayPointIndex': 1,
                            'reachTarget': True, 'error': 0}
                if self.events == 3:
                    self.q = self.commands[0].target
                    index = 0
                else:
                    self.q = self.commands[-1].target
                    index = len(self.commands) - 1
                return {'cmdID': self.batch_id, 'wayPointIndex': index,
                        'reachTarget': True, 'error': NS(value=lambda: self.sdk.event_error)}
        return method


class QueueSDK(FakeSDK):
    Event = NS(moveExecution='moveExecution')
    def __init__(self):
        super().__init__()
        self.never_finish = False
        self.event_error = 0
        self.speed_scales = [0.1, 0.8]
    def ArRobot(self):
        return QueueRobot(self)
    def PyString(self):
        result = NS(text='')
        result.content = lambda: result.text
        return result
    def PyTypeDouble(self):
        result = NS(number=0.0)
        result.content = lambda: result.number
        return result
    def MoveAbsJCommand(self, q, speed, zone):
        return NS(target=q, jointSpeed=0, zone=zone)


class QueueTests(unittest.TestCase):
    def setUp(self):
        self.sdk = QueueSDK()
        self.now = 0
        def clock():
            self.now += .05
            return self.now
        self.patchers = [patch.object(api.time, 'monotonic', clock), patch.object(api.time, 'sleep')]
        for p in self.patchers:
            p.start()
    def tearDown(self):
        for p in self.patchers:
            p.stop()
    def run_motion(self, **kwargs):
        rows = [[.1]*7, [0.]*7, [.1]*7]
        return api.send_dual_trajectory(rows, rows, queued=True, parallel_start=True,
                                       execute=True, sdk=self.sdk, **kwargs)
    def assert_stopped(self):
        for robot in self.sdk.robots:
            self.assertEqual(robot.power, 'off')
            self.assertIn((robot.index, 'stop'), self.sdk.log)
            self.assertIn((robot.index, 'disconnectFromRobot'), self.sdk.log)
    def test_round_trip_waits_for_final_event_and_starts_once(self):
        self.assertTrue(self.run_motion()['executed'])
        last_append = max(i for i, (_, name) in enumerate(self.sdk.log) if name == 'moveAppend')
        first_start = min(i for i, (_, name) in enumerate(self.sdk.log) if name == 'moveStart')
        self.assertLess(last_append, first_start)
        for robot in self.sdk.robots:
            self.assertGreaterEqual(robot.events, 4)
            self.assertEqual([c.target for c in robot.commands], [[0.]*7, [.1]*7])
            self.assertTrue(all(c.zone == 0 for c in robot.commands))
            self.assertEqual(self.sdk.log.count((robot.index, 'moveStart')), 1)
            self.assertEqual(self.sdk.log.count((robot.index, 'moveAppend')), 1)
        self.assert_stopped()
    def test_stale_final_event_cannot_complete_round_trip(self):
        self.sdk.never_finish = True
        with self.assertRaises(TimeoutError):
            self.run_motion(waypoint_timeout=1)
        self.assert_stopped()
    def test_execution_error_stops_both(self):
        self.sdk.event_error = 42
        with self.assertRaisesRegex(RuntimeError, '队列执行失败'):
            self.run_motion()
        self.assert_stopped()
    def test_second_start_failure_stops_both(self):
        self.sdk.failures.add((1, 'moveStart'))
        with self.assertRaisesRegex(RuntimeError, 'moveStart'):
            self.run_motion()
        self.assert_stopped()
    def test_cancel_stops_both(self):
        with self.assertRaises(api.Cancelled):
            self.run_motion(stop_event=NS(is_set=lambda: (1, 'moveStart') in self.sdk.log))
        self.assert_stopped()
    def test_queue_limit_rejected_without_connecting(self):
        with self.assertRaises(ValueError):
            api.send_dual_trajectory([[0.]*7]*102, [[0.]*7]*102, queued=True,
                                     execute=True, sdk=self.sdk)
        self.assertEqual(self.sdk.robots, [])
    def test_demo_has_no_intermediate_stopping_points(self):
        rows = demo.make_sample_actions()
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[1], [0.]*14)
        self.assertEqual(rows[0], rows[-1])
        self.assertEqual(demo.run_actions(rows), {'executed': False, 'waypoints': 3})
    def test_unknown_event_error_is_rejected(self):
        with self.assertRaises(RuntimeError):
            api.event_error_code('unknown')
    def test_current_pose_round_trip_preserves_each_arm_start(self):
        def create():
            robot = QueueRobot(self.sdk)
            robot.q = [0.1 + robot.index * 0.1] * 7
            return robot
        self.sdk.ArRobot = create
        result = api.send_dual_trajectory(None, None, queued=True, zero_from_current=True,
                                         execute=True, sdk=self.sdk, max_step=0.3)
        self.assertTrue(result['executed'])
        for robot in self.sdk.robots:
            expected = [0.1 + robot.index * 0.1] * 7
            self.assertEqual([c.target for c in robot.commands], [[0.]*7, expected])
            self.assertEqual(robot.q, expected)
        self.assert_stopped()
    def test_current_pose_dry_run_never_connects(self):
        result = api.send_dual_trajectory(None, None, queued=True, zero_from_current=True,
                                         sdk=self.sdk)
        self.assertTrue(result['requires_current_pose'])
        self.assertFalse(result['executed'])
        self.assertEqual(self.sdk.robots, [])
        self.assertTrue(demo.run_actions()['requires_current_pose'])
    def test_captured_trajectory_limit_checked_before_power(self):
        with self.assertRaises(ValueError):
            api.send_dual_trajectory(None, None, queued=True, zero_from_current=True,
                                     execute=True, sdk=self.sdk, max_step=0.05)
        self.assertFalse(any(method == 'setPowerState' for _, method in self.sdk.log))
    def test_pose_changes_during_setup_rejected_before_power_on(self):
        def create():
            robot = QueueRobot(self.sdk)
            reads = 0
            def joint_pos(ec):
                nonlocal reads
                reads += 1
                ec['ec'] = 0
                return [0.1 if reads < 3 else 0.2] * 7
            robot.jointPos = joint_pos
            return robot
        self.sdk.ArRobot = create
        with self.assertRaisesRegex(RuntimeError, '准备期间起点发生变化'):
            api.send_dual_trajectory(None, None, queued=True, zero_from_current=True,
                                     execute=True, sdk=self.sdk)
        self.assertFalse(any(method == 'moveStart' for _, method in self.sdk.log))
        self.assert_stopped()
    def test_speed_scales_unified_without_changing_acceleration(self):
        self.run_motion(online_speed_scale=1.0, speed_ratio=0.8)
        self.assertEqual(self.sdk.speed_scales, [1.0, 1.0])
        for robot in self.sdk.robots:
            self.assertTrue(all(c.jointSpeed == 0.8 for c in robot.commands))
            self.assertIn((robot.index, 'getAcceleration'), self.sdk.log)
            self.assertNotIn((robot.index, 'adjustAcceleration'), self.sdk.log)
        self.assert_stopped()
    def test_scale_setting_failure_prevents_start(self):
        self.sdk.failures.add((1, 'adjustSpeedOnline'))
        with self.assertRaisesRegex(RuntimeError, 'adjustSpeedOnline'):
            self.run_motion(online_speed_scale=1.0)
        self.assertFalse(any(method == 'moveStart' for _, method in self.sdk.log))
        self.assert_stopped()
    def test_unspecified_scale_preserves_existing_values(self):
        self.run_motion()
        self.assertEqual(self.sdk.speed_scales, [0.1, 0.8])
    def test_invalid_scale_rejected_before_connecting(self):
        for value in (0, -0.1, 1.1, float('nan'), True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.run_motion(online_speed_scale=value)
        self.assertEqual(self.sdk.robots, [])


if __name__ == '__main__':
    unittest.main()
