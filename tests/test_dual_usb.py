"""Dual station geometry, default sensors and continuous phase transitions."""

import json
import os
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

os.environ.setdefault('MUJOCO_GL', 'egl')
from nubelax_sim.dual_usb import DualUSBEnv, DEFAULT_CONFIG
from nubelax_sim.dual_sequence import DualUSBSequence
from nubelax_sim.usb_task import usb_geometry


class DualUSBTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = DualUSBEnv()

    @classmethod
    def tearDownClass(cls):
        cls.env.close()

    def test_two_perpendicular_physical_sockets_and_default_cameras(self):
        env = self.env
        env.reset(seed=7, options={'fixed_scene': True})
        baseline = json.loads((DEFAULT_CONFIG.parent/'sim_usb_insertion.json').read_text())
        self.assertEqual(env.config['hole_center'], baseline['hole_center'])
        self.assertEqual(env.config['cameras'], baseline['cameras'])
        normals = []
        for port in ('A', 'B'):
            center, quat, name = env.nominal_ports[port]
            body = env.physics.model.body(name)
            np.testing.assert_allclose(body.pos, center)
            frame = Rotation.from_quat(quat).as_matrix()
            normals.append(frame[:, 2])
            rotation = frame @ Rotation.from_euler('x', np.pi).as_matrix()
            geometry = usb_geometry(center+frame[:, 2]*.011, rotation, env.port_configs[port])
            self.assertTrue(geometry['shaft_clear'])
            self.assertAlmostEqual(geometry['depth_m'], .009)
        self.assertAlmostEqual(np.dot(*normals), 0.)
        np.testing.assert_allclose(normals[1], [0, -1, 0], atol=1e-10)

    def test_phase_changes_preserve_time_joints_and_faults(self):
        env = self.env
        env.reset(seed=8)
        before_q, before_t = env.physics.data.qpos.copy(), env.physics.data.time
        count = env.reset_count
        sequence = DualUSBSequence(env, None)
        self.assertGreater(np.linalg.norm(sequence.postures['A']-sequence.postures['B']), .5)
        env.begin_motion()
        env.begin_insertion('B')
        env.begin_motion()
        env.begin_insertion('A')
        np.testing.assert_array_equal(env.physics.data.qpos, before_q)
        self.assertEqual(env.physics.data.time, before_t)
        self.assertEqual(env.reset_count, count)
        env.last_reason = 'force_limit'
        with self.assertRaises(RuntimeError):
            env.begin_motion()
        with self.assertRaises(RuntimeError):
            env.begin_insertion('B')

    def test_invalid_station_is_rejected(self):
        with self.assertRaises(ValueError):
            DualUSBEnv(target_port='C', spec_only=True)


if __name__ == '__main__':
    unittest.main()
