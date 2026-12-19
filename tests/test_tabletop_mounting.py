import unittest

import numpy as np

from tabletop_pick.mounting import gravity_in_base, world_rotation_base, world_translation_waypoints


class MountingTests(unittest.TestCase):
    def setUp(self):
        self.mount = dict(roll=-.89334, pitch=-.17455, yaw=-.46335)
        self.start = np.eye(4)
        self.start[:3, 3] = [.35, .53, .38]

    def test_tilted_up_is_not_base_z(self):
        up = -gravity_in_base(self.mount) / 9.81
        np.testing.assert_allclose(up, [.173665, -.767330, .617289], atol=1e-6)
        np.testing.assert_allclose(world_rotation_base(self.mount) @ up, [0, 0, 1], atol=1e-12)

    def test_all_six_world_directions_preserve_attitude_and_bound_steps(self):
        for axis in range(3):
            for sign in (-1, 1):
                delta = np.eye(3)[axis] * sign * .1
                points = world_translation_waypoints(self.start.flatten(order='F'), delta, self.mount)
                previous = self.start
                for point in points:
                    target = np.array(point['target']).reshape(4, 4, order='F')
                    np.testing.assert_allclose(target[:3, :3], self.start[:3, :3])
                    self.assertLessEqual(np.linalg.norm(target[:3, 3] - previous[:3, 3]), .010000001)
                    previous = target
                np.testing.assert_allclose(world_rotation_base(self.mount) @
                                           (previous[:3, 3] - self.start[:3, 3]), delta, atol=1e-12)

    def test_invalid_limits_rejected(self):
        for delta, step in [([0, 0, .11], .01), ([0, 0, 0], .01),
                            ([0, 0, .1], .03), ([0, 0, float('nan')], .01)]:
            with self.assertRaises(ValueError):
                world_translation_waypoints(self.start.flatten(order='F'), delta, self.mount, step)


if __name__ == '__main__':
    unittest.main()
