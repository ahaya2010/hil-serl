import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import scripts.dual_arm_trajectory as api

Q = [[0.] * 7, [.01] + [0.] * 6]

class FakeRobot:
    def __init__(self, sdk):
        self.sdk = sdk
        self.index = len(sdk.robots)
        sdk.robots.append(self)
        self.q = [0.] * 7
        self.power = 'off'
        self.mode = 'manual'
        self.target = self.q
        self.stopping_ticks = 0

    def connectToRobot(self, ip, local):
        self.sdk.log.append((self.index, 'connect'))

    def __getattr__(self, name):
        def method(*args):
            self.sdk.log.append((self.index, name))
            ec = args[-1]
            ec['ec'] = 0
            if (self.index, name) in self.sdk.failures:
                ec['ec'] = 99
                return
            if name == 'robotInfo': return NS(joint_num=7)
            if name == 'operationState':
                if self.stopping_ticks:
                    self.stopping_ticks -= 1
                    return 'moving'
                return 'idle'
            if name == 'powerState': return self.power
            if name == 'operateMode': return self.mode
            if name == 'jointPos': return self.q
            if name == 'jointVel': return [0.] * 7
            if name == 'getSoftLimit': return True
            if name == 'setPowerState':
                if not args[0] and self.stopping_ticks:
                    ec['ec'] = -20
                    self.sdk.early_power_offs += 1
                    return
                self.power = 'on' if args[0] else 'off'
            if name == 'stop': self.stopping_ticks = self.sdk.stop_delay_ticks
            if name == 'setOperateMode': self.mode = args[0]
            if name == 'moveAppend': self.target = args[0][0].target
            if name == 'moveStart' and not self.sdk.stuck: self.q = self.target
        return method

class FakeSDK:
    OperationState = NS(idle='idle', moving='moving')
    PowerState = NS(on='on', off='off')
    OperateMode = NS(automatic='automatic', manual='manual')
    MotionControlMode = NS(NrtCommandMode='nrt', Idle='idle')
    def __init__(self):
        self.robots, self.log, self.failures = [], [], set()
        self.stuck = False
        self.stop_delay_ticks = 0
        self.early_power_offs = 0
    def ArRobot(self): return FakeRobot(self)
    def PyTypeVectorArrayDouble2(self): return NS(content=lambda: [(-2., 2.)] * 7)
    def MoveAbsJCommand(self, q, speed, zone): return NS(target=q, jointSpeed=0)
    def PyString(self): return NS()

class Tests(unittest.TestCase):
    def setUp(self):
        self.sdk = FakeSDK()
        self.clock = 0
        def tick():
            self.clock += .05
            return self.clock
        self.patches = [patch.object(api.time, 'monotonic', tick), patch.object(api.time, 'sleep')]
        for p in self.patches: p.start()
    def tearDown(self):
        for p in self.patches: p.stop()
    def run_motion(self, left=Q, right=Q, **kwargs):
        return api.send_dual_trajectory(left, right, execute=True, sdk=self.sdk, **kwargs)
    def test_dry_run_does_not_construct_robots(self):
        self.assertFalse(api.send_dual_trajectory(Q, Q, sdk=self.sdk)['executed'])
        self.assertEqual(self.sdk.robots, [])
    def test_invalid_input_rejected_before_connection(self):
        for left in ([], [[0]*6]*2, [[float('nan')]*7]*2, [[True]*7]*2, [[0]*7, [1]*7]):
            with self.subTest(left=left), self.assertRaises(ValueError): self.run_motion(left=left)
        with self.assertRaises(ValueError): self.run_motion(left_ip='ROKAE_HOST_UNSET')
        self.assertEqual(self.sdk.robots, [])
    def test_start_mismatch_does_not_power_on(self):
        with self.assertRaisesRegex(RuntimeError, '首帧'): self.run_motion(left=[[.1]*7]*2)
        self.assertNotIn((0, 'setPowerState'), self.sdk.log)
        self.assertNotIn((1, 'setPowerState'), self.sdk.log)
    def test_limits_checked_for_both_before_power(self):
        with self.assertRaisesRegex(ValueError, '软限位'):
            self.run_motion(right=[[0]*7, [2.1]*7], max_step=3)
        self.assertFalse(any(name == 'setPowerState' for _, name in self.sdk.log))
    def test_success_and_cleanup(self):
        self.assertEqual(self.run_motion(), {'executed': True, 'waypoints': 2})
        for arm in self.sdk.robots:
            self.assertEqual(arm.power, 'off')
            self.assertEqual(arm.q, Q[-1])
        # 同一帧必须两侧入队后才启动。
        starts = [i for i, item in enumerate(self.sdk.log) if item == (0, 'moveStart')]
        for i in starts: self.assertEqual(self.sdk.log[i-1], (1, 'moveAppend'))
    def test_second_start_failure_stops_both_even_if_first_stop_fails(self):
        self.sdk.failures = {(1, 'moveStart'), (0, 'stop')}
        with self.assertRaisesRegex(RuntimeError, 'moveStart'): self.run_motion()
        for i, arm in enumerate(self.sdk.robots):
            self.assertIn((i, 'stop'), self.sdk.log)
            self.assertEqual(arm.power, 'off')
            self.assertIn((i, 'disconnectFromRobot'), self.sdk.log)
    def test_timeout_stops_both(self):
        self.sdk.stuck = True
        with self.assertRaises(TimeoutError): self.run_motion(waypoint_timeout=1)
        for i, arm in enumerate(self.sdk.robots):
            self.assertIn((i, 'stop'), self.sdk.log)
            self.assertEqual(arm.power, 'off')
    def test_cancel_before_connect(self):
        with self.assertRaises(api.Cancelled): self.run_motion(stop_event=NS(is_set=lambda: True))
        self.assertEqual(self.sdk.robots, [])
    def test_cancel_during_motion_stops_both(self):
        def stopped(): return (1, 'moveStart') in self.sdk.log
        with self.assertRaises(api.Cancelled): self.run_motion(stop_event=NS(is_set=stopped))
        for i, arm in enumerate(self.sdk.robots):
            self.assertIn((i, 'stop'), self.sdk.log)
            self.assertEqual(arm.power, 'off')
    def test_power_off_waits_for_deceleration(self):
        self.sdk.stop_delay_ticks = 4
        def stopped(): return (1, 'moveStart') in self.sdk.log
        with self.assertRaises(api.Cancelled): self.run_motion(stop_event=NS(is_set=stopped))
        self.assertEqual(self.sdk.early_power_offs, 0)
        self.assertTrue(all(arm.power == 'off' for arm in self.sdk.robots))
    def test_parallel_start_and_failure_cleanup(self):
        self.assertTrue(self.run_motion(parallel_start=True)['executed'])
        self.sdk = FakeSDK()
        self.sdk.failures = {(1, 'moveStart')}
        with self.assertRaisesRegex(RuntimeError, 'moveStart'): self.run_motion(parallel_start=True)
        self.assertTrue(all(arm.power == 'off' for arm in self.sdk.robots))

if __name__ == '__main__': unittest.main()
