"""Check diagnostic tools without training or robot hardware."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import numpy as np
from stage3_diagnosis import (NubelaXSimEnv, assert_pair, checked_oracle,
                              expected_executed, queue_array)
from stage3_diagnosis_metrics import error_metrics, nearest_distances


class DiagnosisTests(unittest.TestCase):
    def test_oracle_does_not_advance_state_or_queue(self):
        env = NubelaXSimEnv()
        try:
            obs, _ = env.reset(seed=10000)
            before = env.data.time
            command = checked_oracle(env, obs)
            self.assertEqual(env.data.time, before)
            self.assertEqual(command.shape, (6,))
        finally:
            env.close()

    def test_delay_and_safety_prediction(self):
        env = NubelaXSimEnv()
        try:
            for delay in (0, 1, 2):
                obs, _ = env.reset(seed=10001, options={"randomization": {"delay_steps": delay}})
                for _ in range(5):
                    command = np.array([4., -.2, 0., 0., 0., .1])
                    queue = queue_array(env)
                    selected = queue[0] if len(queue) else np.clip(command, -1, 1)
                    expected = expected_executed(obs["state"][0], selected)
                    obs, _, _, _, info = env.step(command)
                    np.testing.assert_allclose(expected, info["executed_action"], atol=3e-6)
        finally:
            env.close()

    def test_pair_rejects_extra_physics_change(self):
        obs = {"state": np.zeros((1, 19))}
        assert_pair(obs, obs, dict(delay_steps=2, friction=.5), dict(delay_steps=0, friction=.5))
        with self.assertRaises(AssertionError):
            assert_pair(obs, obs, dict(delay_steps=2, friction=.5), dict(delay_steps=0, friction=.6))

    def test_constant_actions_do_not_produce_infinite_relative_error(self):
        result = error_metrics(np.zeros((10, 6)), np.zeros((10, 6)), np.arange(10))
        self.assertEqual(result["mse_over_variance"], [None]*6)
        self.assertEqual(result["absolute_gate"], "passed")

    def test_nearest_reference_excludes_same_episode(self):
        values = np.array([[0.], [.1], [2.], [2.1]])
        ids = np.array([0, 0, 1, 1])
        actual = nearest_distances(values, values, ids, ids)
        np.testing.assert_allclose(actual, [2, 1.9, 1.9, 2])


if __name__ == "__main__":
    unittest.main(verbosity=2)
