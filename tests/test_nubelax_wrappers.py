"""Unit tests for the policy-side NubelaX action guard."""

import unittest
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "serl_robot_infra"))

from nubelax.wrappers import NubelaXStateNormalizer, guard_nonpositive_z


class NubelaXZGuardTests(unittest.TestCase):
    def test_positive_z_is_clamped_and_other_axes_are_unchanged(self):
        action = np.array([0.1, -0.2, 0.7, -0.3, 0.4, -0.5], dtype=np.float32)
        guarded, changed = guard_nonpositive_z(action)
        self.assertTrue(changed)
        expected = np.array([0.1, -0.2, 0.0, -0.3, 0.4, -0.5], dtype=np.float32)
        np.testing.assert_array_equal(guarded, expected)
        np.testing.assert_array_equal(
            action, np.array([0.1, -0.2, 0.7, -0.3, 0.4, -0.5], dtype=np.float32)
        )

    def test_nonpositive_z_is_left_unchanged(self):
        action = np.array([0.1, -0.2, -0.7, -0.3, 0.4, -0.5], dtype=np.float32)
        guarded, changed = guard_nonpositive_z(action)
        self.assertFalse(changed)
        np.testing.assert_array_equal(guarded, action)

    def test_invalid_actions_are_rejected(self):
        with self.assertRaises(ValueError):
            guard_nonpositive_z(np.zeros(5, dtype=np.float32))
        with self.assertRaises(ValueError):
            guard_nonpositive_z(np.array([0.0, 0.0, np.nan, 0.0, 0.0, 0.0]))


class NubelaXStateNormalizerTests(unittest.TestCase):
    def test_normalizes_state_and_preserves_images(self):
        # Call the transformation directly to keep this test hardware-free.
        wrapper = object.__new__(NubelaXStateNormalizer)
        wrapper._mean = np.ones(19, dtype=np.float32)
        wrapper._std = np.full(19, 2.0, dtype=np.float32)
        image = np.zeros((1, 128, 128, 3), dtype=np.uint8)
        result = wrapper.observation({"state": np.full((1, 19), 3.0), "image": image})
        np.testing.assert_allclose(result["state"], 1.0)
        np.testing.assert_array_equal(result["image"], image)


if __name__ == "__main__":
    unittest.main(verbosity=2)
