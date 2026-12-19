"""Tabletop height, task isolation and inactive-arm execution contracts."""

from pathlib import Path
import tempfile
import unittest

import numpy as np

from luoshi_sim.data import commit_episode, load_episodes
from luoshi_sim.env import identity, make_env
from luoshi_sim.model import ASSETS


@unittest.skipUnless((ASSETS / 'cache/LICENSE').exists(), 'Fetch AR5 assets first')
class TableTaskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = make_env('table72', images=False, max_steps=2)

    @classmethod
    def tearDownClass(cls):
        cls.env.close()

    def test_height_and_inactive_arm(self):
        env = self.env
        env.reset(seed=123)
        self.assertAlmostEqual(env.model.geom('table').pos[2] + env.model.geom('table').size[2], .72)
        self.assertAlmostEqual(env.data.site('socket_mouth').xpos[2], .75)
        before = env.data.qpos[7:].copy()
        _, _, _, _, info = env.step(np.r_[np.zeros(6), np.ones(6)])
        np.testing.assert_array_equal(info['executed_action'][6:], np.zeros(6))
        np.testing.assert_allclose(before, env.data.qpos[7:], atol=1e-12)

    def test_table_and_dual_have_different_identities(self):
        self.assertNotEqual(identity('table72'), identity('dual_preheld'))
        self.assertNotEqual(identity('table72')['domain'], identity('dual_preheld')['domain'])
        with self.assertRaises(ValueError):
            make_env('unknown')

    def test_cross_task_archive_is_rejected(self):
        from test_luoshi_mujoco import ArchiveTests
        arrays = ArchiveTests().fixture()
        with tempfile.TemporaryDirectory() as tmp:
            commit_episode(Path(tmp), 'one', arrays, dict(task='table72'), 'train')
            self.assertEqual(len(load_episodes(tmp, task='table72')), 1)
            with self.assertRaisesRegex(ValueError, 'task differs'):
                load_episodes(tmp, task='dual_preheld')


if __name__ == '__main__':
    unittest.main()
