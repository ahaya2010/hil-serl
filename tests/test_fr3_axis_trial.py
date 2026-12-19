"""Finite waypoint and bounded feedback checks; no robot connection."""
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch
import tempfile
import threading
import time

import numpy as np
from scipy.spatial.transform import Rotation

SPEC = importlib.util.spec_from_file_location('axis_trial', Path(__file__).resolve().parents[1]/'scripts/fr3_axis_trial.py')
trial = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(trial)


class AxisTrialTests(unittest.TestCase):
    def test_slow_logger_does_not_block_state_publication(self):
        from usb_insertion.timing import Sample
        entered, release = threading.Event(), threading.Event()
        def slow_write(*args):
            entered.set()
            release.wait(1)
        with tempfile.TemporaryDirectory() as folder, patch.object(trial.StateLog, '_write_sample', slow_write):
            buffer = trial.StateLog(Path(folder))
            try:
                first = Sample('robot', 0, time.monotonic_ns(), 0., 'test', {})
                buffer.append(first)
                self.assertTrue(entered.wait(.5))
                second = Sample('robot', 1, time.monotonic_ns(), 1., 'test', {})
                buffer.append(second)
                self.assertEqual(buffer.snapshot(time.monotonic_ns())['robot'][-1].sequence, 1)
            finally:
                release.set()
                buffer.close()

    def test_six_endpoints_each_return_to_same_start(self):
        start = np.eye(4)
        start[:3, 3] = [.45, .46, .15]
        points = trial.waypoints(start)
        self.assertEqual(len(points), 12)
        for i, (_, axis, pose) in enumerate(points):
            np.testing.assert_array_equal(pose[:3, :3], start[:3, :3])
            offset = pose[:3, 3]-start[:3, 3]
            if i % 2:
                np.testing.assert_array_equal(offset, np.zeros(3))
            else:
                self.assertAlmostEqual(abs(offset[axis]), .05)
                np.testing.assert_array_equal(np.delete(offset, axis), np.zeros(2))

    def test_action_has_correct_sign_and_bounded_speed(self):
        current = np.eye(4)
        for _, axis, goal in trial.waypoints(current)[::2]:
            action, distance, angle = trial.action_to_goal(current, goal)
            self.assertAlmostEqual(np.linalg.norm(action[:3])*.005, .003)
            self.assertEqual(np.sign(action[axis]), np.sign(goal[axis, 3]))
            self.assertAlmostEqual(distance, .05)
            self.assertEqual(angle, 0)
        action, _, _ = trial.action_to_goal(current, current)
        np.testing.assert_array_equal(action, np.zeros(6))

    def test_rotation_correction_uses_base_frame_and_limit(self):
        current, goal = np.eye(4), np.eye(4)
        goal[:3, :3] = Rotation.from_rotvec([0, 0, .01]).as_matrix()
        action, _, _ = trial.action_to_goal(current, goal)
        self.assertAlmostEqual(action[5], 1)


if __name__ == '__main__':
    unittest.main()
