"""Mount topology and local-policy entry conditions on the actual MuJoCo model."""

import unittest

import mujoco
import numpy as np

from luoshi_sim.approach import handoff_measurements, initialize_ready
from luoshi_sim.env import make_env
from luoshi_sim.model import ASSETS


@unittest.skipUnless((ASSETS / 'cache/peripherals/zed/zedm.stl').exists(), 'Fetch peripheral assets first')
class SensorRigTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = make_env('table72', images=False)

    @classmethod
    def tearDownClass(cls):
        cls.env.close()

    def test_global_camera_is_fixed_while_wrist_follows_arm(self):
        e = self.env
        e.reset(seed=201)
        global_pose = e.data.camera('scene').xpos.copy()
        wrist_pose = e.data.camera('left_wrist').xpos.copy()
        e.step(np.r_[.1, .1, -.1, np.zeros(9)])
        np.testing.assert_array_equal(global_pose, e.data.camera('scene').xpos)
        self.assertGreater(np.linalg.norm(wrist_pose-e.data.camera('left_wrist').xpos), 1e-5)
        self.assertEqual(e.model.body('left_wrist_camera_body').parentid, e.model.body('left_ag_cad').id)

    def test_actual_gripper_links_are_meshes_with_no_added_free_joints(self):
        e = self.env
        self.assertEqual(e.model.nq, 14)
        for side in ('left','right'):
            g = e.model.geom(side+'_gripper_base_link_visual')
            self.assertEqual(g.type, mujoco.mjtGeom.mjGEOM_MESH)
            self.assertLess(e.model.body(side+'_ag_cad').mass[0], 2)
            self.assertAlmostEqual(e.model.site(side+'_tcp').pos[2], .205)

    def test_far_ready_pose_cannot_be_handed_to_local_policy(self):
        e = self.env
        e.reset(seed=201, options={'spread':0})
        self.assertTrue(handoff_measurements(e)['passed'])
        initialize_ready(e, 201)
        self.assertFalse(handoff_measurements(e)['passed'])
        self.assertGreater(handoff_measurements(e)['tip_gap_m'], .12)


if __name__ == '__main__':
    unittest.main()
