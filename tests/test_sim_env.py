"""P1 physical invariants; runs without robot hardware or display."""

import os
import unittest
from unittest.mock import patch

os.environ.setdefault('MUJOCO_GL', 'egl')
import numpy as np

from nubelax_sim.env import FR3PhysicsEnv


class PhysicsTests(unittest.TestCase):
    def setUp(self):
        self.env = FR3PhysicsEnv(render_images=False)
        self.env.reset(seed=7)

    def tearDown(self):
        self.env.close()

    def test_invalid_action_does_not_advance(self):
        before = self.env.data.qpos.copy()
        time = self.env.data.time
        for action in ([1, 2], [np.nan] * 6, [np.inf] * 6):
            with self.assertRaises(ValueError):
                self.env.step(action)
        np.testing.assert_array_equal(self.env.data.qpos, before)
        self.assertEqual(self.env.data.time, time)

    def test_torque_and_reference_limits(self):
        e = self.env
        e.controller.target_pos += [1, 0, 0]
        start, _ = e.controller.pose()
        previous = e.controller.last_torque.copy()
        ref = e.controller.update()
        self.assertLessEqual(np.linalg.norm(ref[:3] - start), e.config['reference_translation_limit'] + 1e-10)
        self.assertTrue(np.all(np.abs(e.data.ctrl) <= e.config['torque_limits']))
        self.assertTrue(np.all(np.abs(e.data.ctrl - previous) <= np.array(e.config['torque_rate_limits']) * .001 + 1e-10))

    def test_clipped_command_and_copied_observation(self):
        obs = self.env._observation()
        before = obs['state'].copy()
        next_obs, _, _, _, info = self.env.step(np.ones(6) * 10)
        np.testing.assert_array_equal(info['executed_action'], np.ones(6))
        np.testing.assert_array_equal(obs['state'], before)
        self.assertFalse(np.shares_memory(obs['state'], next_obs['state']))
        self.assertEqual(info['substeps'], 50)

    def test_reset_determinism(self):
        first, _ = self.env.reset(seed=11)
        self.env.step(np.ones(6) * .1)
        second, _ = self.env.reset(seed=11)
        np.testing.assert_array_equal(first['state'], second['state'])
        self.assertEqual(self.env.data.ncon, 0)

    def test_open_bore_and_wall_collision_masks(self):
        e = self.env
        for i in range(e.config['wall_segments']):
            geom = e.model.geom(f'hole_wall_{i}')
            self.assertEqual(geom.type[0], e.mj.mjtGeom.mjGEOM_BOX)
            self.assertNotEqual(int(geom.contype[0]), 0)
        # A slow downward command offset onto the rim must generate upward force.
        e.reset(options={'tip_offset': [.014, 0, 0]})
        max_up = 0
        for _ in range(150):
            _, _, terminated, _, info = e.step([0, 0, -.2, 0, 0, 0])
            self.assertFalse(terminated)
            max_up = max(max_up, info['wrench'][2])
        self.assertGreater(max_up, .1)
        self.assertGreater(info['tip_position'][2], .1995)

    def test_force_fault_latches(self):
        e = self.env
        e.reset(options={'tip_offset': [.014, 0, 0]})
        # Lower the test threshold, not the physical stiffness or contact geometry.
        e.config['force_limit'] = .2
        for _ in range(150):
            _, _, terminated, truncated, info = e.step([0, 0, -.2, 0, 0, 0])
            if terminated:
                break
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertEqual(info['termination_reason'], 'force_limit')
        with self.assertRaises(RuntimeError):
            e.step(np.zeros(6))

    def test_failed_reset_requires_new_reset(self):
        with patch.object(self.env, "_ik", side_effect=RuntimeError("IK failure")):
            with self.assertRaises(RuntimeError):
                self.env.reset()
        with self.assertRaises(RuntimeError):
            self.env.step(np.zeros(6))
        self.env.reset()
        self.env.step(np.zeros(6))

    def test_closed_environment_rejects_work(self):
        self.env.close()
        self.env.close()
        with self.assertRaises(RuntimeError):
            self.env.step(np.zeros(6))
        with self.assertRaises(RuntimeError):
            self.env.reset()
        with self.assertRaises(RuntimeError):
            self.env.render_camera()


if __name__ == '__main__':
    unittest.main()
