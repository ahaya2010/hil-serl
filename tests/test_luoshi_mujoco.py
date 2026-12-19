"""AR5 physics contracts and archive fault tests; no robot/mouse access."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from luoshi_sim.data import commit_episode, load_episodes, record_episode, validate_episode
from luoshi_sim.env import DualInsertionEnv
from luoshi_sim.model import ASSETS
from luoshi_sim.layout import BASES, BASE_ROTATIONS, LAYOUT, load_layout
from serl_launcher.utils.proprioception import (
    fit_luoshi_proprioception, periodic_features, proprioception_parameters, scaled_features)


class LuoshiScalingTests(unittest.TestCase):
    def test_pedestal_dimensions_and_horizontal_mounts(self):
        self.assertAlmostEqual(np.linalg.norm(BASES['left'] - BASES['right']), .08)
        for side in BASES:
            self.assertAlmostEqual(BASES[side][2], 1.3)
            np.testing.assert_allclose(BASE_ROTATIONS[side].T @ BASE_ROTATIONS[side], np.eye(3), atol=1e-12)
        np.testing.assert_allclose(BASE_ROTATIONS['left'][:, 2], [-1, 0, 0], atol=1e-12)
        np.testing.assert_allclose(BASE_ROTATIONS['right'][:, 2], [1, 0, 0], atol=1e-12)

    def test_bad_mount_transform_is_rejected(self):
        import copy
        value = copy.deepcopy(LAYOUT)
        value['mounts']['left']['rpy_deg'] = [0, 0]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'mount.json'
            path.write_text(json.dumps(value))
            with self.assertRaises(ValueError):
                load_layout(path)

    def test_luoshi_and_fr3_transforms_are_separate(self):
        values = np.random.default_rng(4).normal(size=(20, 1, 105))
        config = fit_luoshi_proprioception(values)
        mean, scale = proprioception_parameters(config)
        result = scaled_features(values, mean, scale)
        np.testing.assert_allclose(result.mean((0, 1)), 0, atol=1e-14)
        fr3 = np.zeros((1, 19))
        np.testing.assert_array_equal(scaled_features(fr3, [0]*22, [1]*22), periodic_features(fr3))
        with self.assertRaises(ValueError):
            proprioception_parameters(dict(config, mean=[0]*19))


@unittest.skipUnless((ASSETS / 'cache/LICENSE').exists(), 'Run fetch_luoshi_assets.py first')
class PhysicsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = DualInsertionEnv(images=False, max_steps=2)

    @classmethod
    def tearDownClass(cls):
        cls.env.close()

    def test_invalid_action_is_rejected_before_physics(self):
        self.env.reset(seed=123)
        before = self.env.data.qpos.copy()
        for action in (np.zeros(6), np.full(12, np.nan)):
            with self.assertRaises(ValueError):
                self.env.step(action)
        np.testing.assert_array_equal(self.env.data.qpos, before)

    def test_observation_uses_full_mount_rotation(self):
        obs, _ = self.env.reset(seed=123)
        for k, side in enumerate(('left', 'right')):
            p = self.env.data.site(side + '_tcp').xpos
            expected = BASE_ROTATIONS[side].T @ (p - BASES[side])
            np.testing.assert_allclose(obs['state'][0, k*48+14:k*48+17], expected, atol=1e-7)

    def test_timeout_preserves_bootstrap_and_forces_reset(self):
        self.env.reset(seed=123)
        self.env.step(np.zeros(12))
        _, _, term, trunc, info = self.env.step(np.zeros(12))
        self.assertFalse(term)
        self.assertTrue(trunc)
        self.assertEqual(info['bootstrap_mask'], 1)
        with self.assertRaises(RuntimeError):
            self.env.step(np.zeros(12))


class ArchiveTests(unittest.TestCase):
    def fixture(self):
        # Artificial unit-test images, never exported as simulation demonstrations.
        rng = np.random.default_rng(2)
        arrays = dict(obs_state=np.zeros((4, 1, 105), np.float32),
            actions=np.zeros((3, 12), np.float32), proposed_actions=np.ones((3, 12), np.float32),
            rewards=np.array([0, 0, 1], np.float32), masks=np.array([1, 1, 0], np.float32),
            dones=np.array([False, False, True]), sources=np.array([0, 1, 1], np.uint8),
            terminated=np.array([False, False, True]), truncated=np.zeros(3, bool),
            geometry=np.zeros((3, 3)), sim_times=np.arange(4)*.05)
        for key in ('left_wrist', 'right_wrist', 'scene'):
            arrays['obs_' + key] = rng.integers(0, 256, (4, 1, 128, 128, 3), np.uint8)
        return arrays

    def test_archive_roundtrip_and_corruption(self):
        arrays = self.fixture()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            entry = commit_episode(root, 'test', arrays, {}, 'train', corrections=True)
            loaded = load_episodes(root)
            self.assertEqual(len(loaded), 1)
            with np.load(root / entry['corrections']['file']) as correction:
                np.testing.assert_array_equal(correction['indices'], [1, 2])
                np.testing.assert_array_equal(correction['masks'], [1, 0])
            with self.assertRaises(FileExistsError):
                commit_episode(root, 'test', arrays, {}, 'train')
            (root / entry['corrections']['file']).write_bytes(b'broken')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                load_episodes(root)

    def test_operator_interrupt_commits_valid_prefix_and_preserves_proposal(self):
        from types import SimpleNamespace
        arrays = self.fixture()
        obs = {key[4:]: value[0] for key, value in arrays.items() if key.startswith('obs_')}
        class Env:
            max_steps = 4
            data = SimpleNamespace(time=0.)
            def reset(self, **kwargs):
                return obs, {}
            def step(self, action):
                self.data.time += .05
                return obs, .1, False, False, dict(executed_action=action, success=False,
                    failure=None, peak_contact_force_n=0., geometry=dict(depth_m=0., lateral_m=.1, tilt_rad=0.))
        def operator(obs, env, step):
            if step:
                raise RuntimeError('test input disconnected')
            return np.ones(12)*.2, 'human', np.ones(12)*.1
        saved, summary = record_episode(Env(), 7, operator)
        self.assertIn('disconnected', summary['abort_reason'])
        self.assertTrue(summary['truncated'])
        self.assertTrue(summary['human_participated'])
        np.testing.assert_allclose(saved['proposed_actions'], .2)
        np.testing.assert_allclose(saved['actions'], .1)
        np.testing.assert_array_equal(saved['masks'], [1])

    def test_timeout_is_not_silently_converted_to_terminal(self):
        arrays = self.fixture()
        arrays['truncated'][-1] = True
        arrays['terminated'][-1] = False
        with self.assertRaises(AssertionError):
            validate_episode(arrays)
        arrays['masks'][-1] = 1.
        validate_episode(arrays)

    def test_orphans_are_ignored_and_domain_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'buffer').mkdir()
            (root / 'buffer/orphan.npz').write_bytes(b'not committed')
            self.assertEqual(load_episodes(root), [])
            commit_episode(root, 'test', self.fixture(), {}, 'train')
            marker = root / 'commits/test.json'
            value = json.loads(marker.read_text())
            value['identity']['domain'] = 'some-other-robot'
            marker.write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError, 'identity'):
                load_episodes(root)


if __name__ == '__main__':
    unittest.main()
