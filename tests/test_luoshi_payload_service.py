"""Maintenance guards and readback validation with a fake SDK, no hardware."""
import copy
from types import SimpleNamespace as NS
import unittest

from luoshi_env.payload_service import restore_payload


LOAD = dict(mass_kg=1.4, cog_m=[0., 0., .09], inertia_kg_m2=[0., 0., 0.])


def make_load(mass, cog, inertia):
    return NS(mass=mass, cog=cog, inertia=inertia)


SDK = NS(OperationState=NS(idle='idle'), PowerState=NS(off='off'), Load=make_load)


class Robot:
    def __init__(self):
        self.power, self.operation = 'off', 'idle'
        self.tool = NS(load=make_load(0., [0.] * 3, [0.] * 3),
                       end=NS(trans=[.02, .03, .04], rpy=[.1, .2, .3]),
                       ref=NS(trans=[.01, 0., 0.], rpy=[.2, 0., 0.]))
        self.writes = 0
        self.reject = self.bad_load = self.bad_frame = False

    def powerState(self, ec):
        ec['ec'] = 0
        return self.power

    def operationState(self, ec):
        ec['ec'] = 0
        return self.operation

    def toolset(self, ec):
        ec['ec'] = 0
        return copy.deepcopy(self.tool)

    def setToolset(self, tool, ec):
        self.writes += 1
        ec['ec'] = -1 if self.reject else 0
        if self.reject:
            return
        self.tool = copy.deepcopy(tool)
        if self.bad_load:
            self.tool.load.mass = 0.
        if self.bad_frame:
            self.tool.end.trans[0] += .01


class PayloadServiceTests(unittest.TestCase):
    def test_restore_load_preserves_frames_and_state(self):
        robot = Robot()
        before = copy.deepcopy(robot.tool)
        report = {}
        restore_payload(SDK, robot, LOAD, report)
        self.assertEqual(report['status'], 'restored')
        self.assertEqual(robot.writes, 1)
        self.assertEqual(robot.tool.end, before.end)
        self.assertEqual(robot.tool.ref, before.ref)
        self.assertEqual(robot.tool.load.mass, 1.4)
        self.assertEqual((robot.power, robot.operation), ('off', 'idle'))

    def test_matching_load_does_not_write(self):
        robot = Robot()
        robot.tool.load = make_load(1.4, [0., 0., .09], [0.] * 3)
        report = {}
        restore_payload(SDK, robot, LOAD, report)
        self.assertEqual(robot.writes, 0)
        self.assertEqual(report['status'], 'already_matches')

    def test_powered_or_moving_robot_is_not_modified(self):
        for field, value in [('power', 'on'), ('operation', 'rtControlling')]:
            with self.subTest(field=field):
                robot = Robot()
                setattr(robot, field, value)
                with self.assertRaises(RuntimeError):
                    restore_payload(SDK, robot, LOAD, {})
                self.assertEqual(robot.writes, 0)

    def test_rejected_or_incorrect_write_is_not_success(self):
        for failure in ('reject', 'bad_load', 'bad_frame'):
            with self.subTest(failure=failure):
                robot = Robot()
                setattr(robot, failure, True)
                report = {}
                with self.assertRaises((RuntimeError, ValueError)):
                    restore_payload(SDK, robot, LOAD, report)
                self.assertNotIn('status', report)
                self.assertTrue(report['write_attempted'])

    def test_invalid_profile_does_not_write(self):
        robot = Robot()
        with self.assertRaises(ValueError):
            restore_payload(SDK, robot, dict(LOAD, mass_kg=0.), {})
        self.assertEqual(robot.writes, 0)


if __name__ == '__main__':
    unittest.main()
