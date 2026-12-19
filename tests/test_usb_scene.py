"""USB mechanical collision-envelope counterexample; no real robot or display."""

import os
from pathlib import Path
import unittest

import numpy as np

os.environ.setdefault('MUJOCO_GL', 'egl')
from nubelax_sim.env import FR3PhysicsEnv

ROOT = Path(__file__).resolve().parents[1]


class USBSceneTests(unittest.TestCase):
    def test_offset_plug_is_physically_blocked(self):
        env = FR3PhysicsEnv(ROOT/'configs/sim_usb_demo.json', render_images=False)
        try:
            env.reset(seed=24, options={'tip_offset': [.004, 0, 0]})
            touched = False
            for _ in range(120):
                _, _, terminated, truncated, info = env.step([0, 0, -.22, 0, 0, 0])
                touched |= env.data.ncon > 0
                if terminated or truncated:
                    break
            self.assertTrue(touched)
            self.assertGreater(env.peak_force, .1)
            # Misaligned plug cannot reach the 9 mm seated demo pose.
            self.assertGreater(env.data.site_xpos[env.tip_id][2], env.config['hole_center'][2]-.001)
            self.assertTrue(np.isfinite(env.data.qpos).all())
        finally:
            env.close()

    def test_cylinder_default_is_preserved(self):
        env = FR3PhysicsEnv(ROOT/'configs/sim_p2_l1.json', render_images=False)
        try:
            self.assertEqual(env.model.geom('peg').type, env.mj.mjtGeom.mjGEOM_CYLINDER)
            self.assertIsNotNone(env.model.geom('hole_wall_23'))
        finally:
            env.close()


if __name__ == '__main__':
    unittest.main()
