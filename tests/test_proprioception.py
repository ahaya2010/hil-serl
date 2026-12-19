import unittest

import numpy as np

from serl_launcher.utils.proprioception import (
    fit_proprioception, periodic_features, proprioception_parameters,
    fit_reward_history,
)


class ProprioceptionTests(unittest.TestCase):
    def test_history_statistics_use_positive_training_histories_per_lag(self):
        states = np.zeros((3,5,19))
        states[:2,:,2] = [.205,.2048,.2046,.2045,.2044]
        states[2] = 100.
        config = fit_reward_history(states,[1,1,0])
        mean, scale = proprioception_parameters(config)
        self.assertEqual(np.asarray(mean).shape,(5,22))
        normalized = (periodic_features(states[:2])-mean)/scale
        np.testing.assert_allclose(normalized,0.,atol=1e-10)
        shifted=states[0].copy();shifted[0,2]+=.00001
        difference=(periodic_features(shifted)-mean)/scale
        self.assertAlmostEqual(difference[0,2],1.)
        np.testing.assert_allclose(difference[1:],0.,atol=1e-10)
    def test_equivalent_angles_and_branch_cut(self):
        state = np.zeros((3, 19))
        state[:, 3] = [np.pi, -np.pi, 3*np.pi]
        encoded = periodic_features(state)
        np.testing.assert_allclose(encoded, np.repeat(encoded[:1], 3, 0), atol=1e-14)
        state[:, 3] = [np.pi-1e-6, -np.pi+1e-6, np.pi]
        self.assertLess(np.max(np.abs(np.diff(periodic_features(state), axis=0))), 3e-6)

    def test_fit_and_noise_floors(self):
        training = np.zeros((2, 1, 19))
        training[:, 0, 0] = [.499, .501]
        config = fit_proprioception(training)
        mean, scale = proprioception_parameters(config)
        self.assertEqual(config['fitted_frames'], 2)
        self.assertEqual(mean[0], .5)
        self.assertAlmostEqual(scale[0], .001)
        self.assertTrue(np.all(np.asarray(scale) > 0))
        # A held-out state is transformed, never used to refit the statistics.
        held_out = training[:1].copy()
        held_out[..., 0] = 1.5
        transformed = (periodic_features(held_out)-mean)/scale
        self.assertAlmostEqual(float(transformed[0, 0, 0]), 1000.)
        self.assertEqual(config['mean'][0], .5)

    def test_invalid_schema_and_statistics(self):
        with self.assertRaises(ValueError):
            periodic_features(np.zeros(18))
        config = fit_proprioception(np.zeros((1, 19)))
        config['scale'][0] = 0
        with self.assertRaises(ValueError):
            proprioception_parameters(config)


if __name__ == '__main__':
    unittest.main()
