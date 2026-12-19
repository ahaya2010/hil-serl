"""Model camera selection survives training, BC-to-SAC and deployment."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from luoshi_env.model_cameras import policy_image_keys, require_same_cameras
from luoshi_env.model_inputs import fit_inputs, transform_observation, VisualHistory
from luoshi_env.policies import create_agent, CheckpointPolicy


class PolicyCameraTests(unittest.TestCase):
    def test_legacy_defaults_and_resume_selection(self):
        task = dict(images={'wrist_left': {}, 'scene': {}})
        self.assertEqual(policy_image_keys(task, {}), ('wrist_left', 'scene'))
        model = dict(image_keys=['scene'])
        self.assertEqual(require_same_cameras(task, model, None), ('scene',))
        self.assertEqual(require_same_cameras(task, model, ['scene']), ('scene',))
        for keys in ([], ['unknown'], ['scene', 'scene'], ['wrist_left']):
            with self.assertRaises(ValueError):
                require_same_cameras(task, model, keys)
        obs = dict(state=np.zeros((1, 23)), scene=np.zeros((1, 8, 8, 3)), wrist_left='unused')
        self.assertEqual(set(transform_observation(obs, None, ('scene',))), {'state', 'scene'})

    def test_bc_sac_single_camera_updates_and_restore(self):
        import jax
        from flax.traverse_util import flatten_dict
        from luoshi_env.episodes import digest
        from luoshi_env.learning import batch
        from luoshi_env.sac_agent import initialize_from_bc
        from serl_launcher.utils.offline_training import save_snapshot
        task = dict(images={'wrist_left': {}, 'scene': {}}, state_shape=[1, 23],
                    image_shape=[1, 128, 128, 3], action_shape=[6])
        for camera in ('wrist_left', 'scene'):
            with self.subTest(camera=camera):
                obs = dict(state=np.zeros((1, 23), np.float32),
                           **{camera: np.zeros((1, 128, 128, 3), np.uint8)})
                inputs = fit_inputs([dict(observations=obs)], 'no-dq', 'both', 2)
                model = dict(kind='bc', seed=5, encoder='resnet-pretrained',
                             image_keys=[camera], inputs=inputs, augmentation='temporal-consistent-crop-v1')
                window = VisualHistory(2, (camera,)).append(obs)
                row = dict(observations=window, next_observations=window,
                           actions=np.zeros(6, np.float32), rewards=np.float32(0),
                           masks=np.float32(1), dones=False)
                bc = create_agent(task, model)
                bc, metrics = bc.update(batch([row, row]))
                self.assertTrue(all(np.isfinite(np.asarray(v)).all() for v in jax.tree_util.tree_leaves(metrics)))
                other = 'scene' if camera == 'wrist_left' else 'wrist_left'
                self.assertFalse(any('encoder_'+other in str(k) for k in flatten_dict(bc.state.params)))
                with tempfile.TemporaryDirectory() as directory:
                    cp = save_snapshot(Path(directory)/'bc', bc.state,
                        dict(model=model, contract=task, contract_sha256=digest(task)))
                    policy = CheckpointPolicy(cp, task)
                    policy.warmup()
                    np.testing.assert_allclose(policy.propose(window), bc.sample_actions(window, argmax=True), atol=1e-6)
                    np.testing.assert_array_equal(policy.propose(window), policy.propose(dict(window, **{other: 'unused'})))
                    sac_model = dict(model, kind='sac', architecture='bc-initialized-sac-v1',
                        sac=dict(actor_lr=1e-5, critic_lr=3e-4, temperature_lr=1e-5,
                                 temperature_init=.01, discount=.995, tau=.005, target_entropy=-3))
                    sac = initialize_from_bc(create_agent(task, sac_model), bc)
                    np.testing.assert_allclose(sac.sample_actions(window, argmax=True), bc.sample_actions(window, argmax=True), atol=1e-6)
                    sac, metrics = sac.update(batch([row, row]))
                    self.assertTrue(all(np.isfinite(np.asarray(v)).all() for v in jax.tree_util.tree_leaves(metrics)))
                    cp = save_snapshot(Path(directory)/'sac', sac.state,
                        dict(model=sac_model, contract=task, contract_sha256=digest(task)))
                    policy = CheckpointPolicy(cp, task)
                    policy.warmup()
                    np.testing.assert_allclose(policy.propose(window), sac.sample_actions(window, argmax=True), atol=1e-6)
                    self.assertEqual(policy.info['image_keys'], [camera])


if __name__ == '__main__':
    unittest.main()
