"""USB geometry counterexamples and preheld environment semantics."""

import copy
import json
import os
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

os.environ.setdefault('MUJOCO_GL', 'egl')
from nubelax_sim.task import InsertionTask
from nubelax_sim.usb_task import USBInsertionEnv, DEFAULT_CONFIG, usb_geometry
from nubelax_sim.demo_provider import target_action


class USBGeometryTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads(DEFAULT_CONFIG.read_text())
        self.rotation = Rotation.from_euler('x', np.pi).as_matrix()
        self.position = np.array(self.config['hole_center']) + [0, 0, .011]

    def test_rectangular_yaw_and_wall_counterexamples(self):
        good = usb_geometry(self.position, self.rotation, self.config)
        self.assertTrue(good['shaft_clear'])
        self.assertAlmostEqual(good['depth_m'], .009)
        yaw = Rotation.from_euler('z', np.pi/2).as_matrix() @ self.rotation
        wrong = usb_geometry(self.position, yaw, self.config)
        self.assertFalse(wrong['shaft_clear'])
        self.assertEqual(InsertionTask(self.config).update(1, wrong, 0, 0), 'invalid_geometry')
        offset = usb_geometry(self.position + [0, .001, 0], self.rotation, self.config)
        self.assertFalse(offset['shaft_clear'])

    def test_shallow_and_reverse_polarity_not_success(self):
        for position, rotation in (
                (self.position + [0, 0, .002], self.rotation),
                (self.position, Rotation.from_euler('z', np.pi).as_matrix() @ self.rotation)):
            geometry = usb_geometry(position, rotation, self.config)
            task = InsertionTask(self.config)
            self.assertNotEqual(task.update(0, geometry, 0, 0), 'success')
            self.assertNotEqual(task.update(1, geometry, 0, 0), 'success')

    def test_rotated_fixture_keeps_local_geometry(self):
        c = copy.deepcopy(self.config)
        r = Rotation.from_euler('xyz', [.1, -.2, .4]).as_matrix()
        c['fixture_quaternion_xyzw'] = Rotation.from_matrix(r).as_quat().tolist()
        p = np.array(c['hole_center']) + r @ [0, 0, .011]
        geometry = usb_geometry(p, r @ self.rotation, c)
        self.assertTrue(geometry['shaft_clear'])
        self.assertAlmostEqual(geometry['depth_m'], .009)
        self.assertLess(geometry['yaw_rad'], 1e-10)


class USBEnvironmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = USBInsertionEnv()

    @classmethod
    def tearDownClass(cls):
        cls.env.close()

    def test_default_cameras_and_hidden_socket_position(self):
        default = json.loads((DEFAULT_CONFIG.parent / 'sim_p2_l1.json').read_text())
        self.assertEqual(self.env.config['cameras'], default['cameras'])
        first, _ = self.env.reset(seed=271, options={'socket_offset': [-.003, 0, 0]})
        second, _ = self.env.reset(seed=271, options={'socket_offset': [.003, 0, 0]})
        self.assertTrue(self.env.observation_space.contains(second))
        np.testing.assert_allclose(first['state'], second['state'], atol=1e-5, rtol=0)
        self.assertGreater(np.mean(np.abs(first['wrist_1'].astype(float)-second['wrist_1'])), .5)

    def test_success_then_withdraw_without_joint_reset(self):
        self.env.reset(seed=33)
        with self.assertRaises(RuntimeError):
            self.env.begin_withdrawal()
        phase = 'align'
        for _ in range(300):
            g = self.env.geometry()
            if g['lateral_m'] < .00012 and g['tilt_rad'] < .004 and g['depth_m'] >= -.011:
                phase = 'insert'
            _, reward, terminated, truncated, info = self.env.step(
                target_action(self.env, [0, 0, .01 if phase == 'align' else -.009]))
            if terminated or truncated:
                break
        self.assertTrue(info['succeed'])
        self.assertEqual(reward, 1.)
        before = self.env.physics.data.qpos.copy()
        self.env.begin_withdrawal()
        np.testing.assert_array_equal(before, self.env.physics.data.qpos)
        for _ in range(120):
            _, _, terminated, truncated, _ = self.env.physics.step([0, 0, .3, 0, 0, 0])
            if self.env.geometry()['depth_m'] < -.015 or terminated or truncated:
                break
        self.assertFalse(terminated or truncated)
        self.assertLess(self.env.geometry()['depth_m'], -.015)
        self.env.reset(seed=34)
        self.assertEqual(self.env.physics.substep_callback, self.env._substep)


if __name__ == '__main__':
    unittest.main()
