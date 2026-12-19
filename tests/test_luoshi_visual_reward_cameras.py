import tempfile
import unittest
from pathlib import Path

import numpy as np

from luoshi_env.reward_inference import classifier_image_keys, VisualInsertionModel


class ClassifierCameraTests(unittest.TestCase):
    def test_subset_preserves_full_recording_contract(self):
        contract = {'images': {'wrist_left': {}, 'scene': {}}}
        self.assertEqual(classifier_image_keys(contract), ('wrist_left', 'scene'))
        self.assertEqual(classifier_image_keys(contract, ['wrist_left']), ('wrist_left',))
        self.assertEqual(list(contract['images']), ['wrist_left', 'scene'])
        for keys in ([], ['unknown'], ['wrist_left', 'wrist_left']):
            with self.assertRaises(ValueError):
                classifier_image_keys(contract, keys)

    def test_single_camera_checkpoint_restore_and_extra_camera_ignored(self):
        from serl_launcher.utils.tensorflow_utils import configure_tensorflow_cpu
        configure_tensorflow_cpu()
        import jax
        from serl_launcher.networks.reward_classifier import create_classifier
        from serl_launcher.utils.offline_training import save_snapshot
        contract = {'images': {'wrist_left': {}, 'scene': {}}}
        obs = {'wrist_left': np.zeros((1, 128, 128, 3), np.uint8)}
        state = create_classifier(jax.random.PRNGKey(44), obs, ['wrist_left'])
        expected = float(jax.nn.sigmoid(state.apply_fn({'params': state.params}, obs, train=False)).reshape(-1)[0])
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = save_snapshot(Path(directory), state, dict(
                kind='visual-inserted-classifier', task='insertion_only',
                contract=contract, image_keys=['wrist_left'], seed=44))
            model = VisualInsertionModel(checkpoint, contract)
            self.assertAlmostEqual(model.probability(obs), expected, places=6)
            self.assertEqual(model.probability(obs), model.probability(dict(obs, scene='unused')))
            with self.assertRaises(KeyError):
                model.probability({'scene': obs['wrist_left']})
            with self.assertRaises(ValueError):
                VisualInsertionModel(checkpoint, {'images': {'wrist_left': {}}})


if __name__ == '__main__':
    unittest.main()
