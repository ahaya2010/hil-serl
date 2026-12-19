"""Offline constraints for a staged return; does not connect to devices."""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from tabletop_pick.reference import pose_matrix, return_waypoints, segment_fields, upward_test_waypoints


def flat(pose):
    return pose.flatten(order='F').tolist()


class ReturnTests(unittest.TestCase):
    def test_five_cm_test_preserves_orientation_and_horizontal_position(self):
        start = np.eye(4)
        start[:3, :3] = Rotation.from_euler('xyz', [.2, -.5, 1.]).as_matrix()
        start[:3, 3] = [.35, .5, .35]
        poses = [pose_matrix(p['target']) for p in upward_test_waypoints(flat(start))]
        for pose in poses:
            np.testing.assert_array_equal(pose[:3, :3], start[:3, :3])
            np.testing.assert_array_equal(pose[:2, 3], start[:2, 3])
        steps = np.diff([start[2, 3]] + [p[2, 3] for p in poses])
        self.assertTrue(np.all(steps > 0))
        self.assertTrue(np.all(steps <= .010000001))
        self.assertAlmostEqual(poses[-1][2, 3] - start[2, 3], .05)
        for bad in (0, -.01, .051, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                upward_test_waypoints(flat(start), bad)

    def test_rotation_then_horizontal_then_bounded_vertical_approach(self):
        start = np.eye(4)
        start[:3, 3] = [.3, .4, .35]
        reference = start.copy()
        reference[:3, 3] = [.35, .5, .24]
        reference[:3, :3] = Rotation.from_euler('y', 10, degrees=True).as_matrix()
        points = return_waypoints(flat(start), flat(reference))
        previous = start
        phases = []
        for point in points:
            pose = pose_matrix(point['target'])
            phases.append(point['kind'])
            self.assertLessEqual(np.linalg.norm(pose[:3, 3] - previous[:3, 3]), .020001)
            self.assertGreaterEqual(pose[2, 3], .243 - 1e-9)
            if point['kind'] == 'align_orientation_above_platform':
                np.testing.assert_allclose(pose[:3, 3], start[:3, 3])
            if point['kind'] == 'translate_above_grasp':
                self.assertEqual(pose[2, 3], start[2, 3])
            if point['kind'] == 'approach_grasp_from_above':
                np.testing.assert_allclose(pose[:2, 3], reference[:2, 3])
            previous = pose
        np.testing.assert_allclose(previous[:3, 3], [.35, .5, .243])

    def test_low_start_and_large_rotation_rejected(self):
        reference = np.eye(4)
        start = reference.copy()
        start[2, 3] = .02
        with self.assertRaises(ValueError):
            return_waypoints(flat(start), flat(reference))
        start[2, 3] = .10
        start[:3, :3] = Rotation.from_euler('z', 30, degrees=True).as_matrix()
        with self.assertRaises(ValueError):
            return_waypoints(flat(start), flat(reference))

    def test_stopped_state_cannot_prepare_motion(self):
        with self.assertRaisesRegex(ValueError, 'Idle'):
            segment_fields(dict(ok=True, has_errors=False, robot_mode=5), flat(np.eye(4)), 0)

    def test_invalid_pose_rejected(self):
        pose = np.eye(4)
        pose[0, 0] = 2
        with self.assertRaises(ValueError):
            pose_matrix(flat(pose))


if __name__ == '__main__':
    unittest.main()
