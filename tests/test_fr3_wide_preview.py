"""Offline target preview tests; no robot, camera, or HID access."""

import importlib.util
from pathlib import Path
import unittest

import numpy as np

PATH = Path(__file__).resolve().parents[1] / "scripts/fr3_wide_teleop_preview.py"
SPEC = importlib.util.spec_from_file_location("wide_preview", PATH)
preview = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(preview)


class WidePreviewTests(unittest.TestCase):
    def setUp(self):
        self.config = preview.make_config([0.4, 0.2, 0.5], "offline")

    def test_fixed_workspace_and_invalid_geometry(self):
        preview.validate(self.config)
        np.testing.assert_allclose(self.config["workspace_high"], [0.8, 0.6, 0.9])
        self.config["workspace_low"][0] = 0.9
        with self.assertRaises(ValueError):
            preview.validate(self.config)

    def test_sensitivity_never_exceeds_normalized_speed(self):
        settings = dict(self.config["input"], translation_gain=10)
        mapped = preview.map_input([1, 1, 1, 1, 1, 1], settings, "all")
        self.assertAlmostEqual(np.linalg.norm(mapped[:3]), 1)
        self.assertAlmostEqual(np.linalg.norm(mapped[3:]), 1)
        zero = preview.map_input([0.07] * 6, settings, "all")
        np.testing.assert_array_equal(zero, np.zeros(6))
        with self.assertRaises(ValueError):
            preview.map_input([float("nan")] * 6, settings, "all")

    def test_boundary_allows_retreat_and_tangential_motion(self):
        position = np.array([0.8, 0.2, 0.5])
        forward = np.array([1, 1, 0, 0, 0, 0], dtype=float) / np.sqrt(2)
        target, _, limited = preview.advance(position, np.eye(3), forward, self.config, 0.05)
        self.assertTrue(limited)
        self.assertEqual(target[0], 0.8)
        self.assertGreater(target[1], 0.2)
        retreat = np.array([-1, 0, 0, 0, 0, 0], dtype=float)
        target, _, limited = preview.advance(target, np.eye(3), retreat, self.config, 0.05)
        self.assertFalse(limited)
        self.assertLess(target[0], 0.8)

    def test_rotation_and_timing_gap(self):
        action = np.array([0, 0, 0, 0, 0, 1], dtype=float)
        p = np.array(self.config["fixed_center_m"])
        target, rotation, _ = preview.advance(p, np.eye(3), action, self.config, 0.05)
        np.testing.assert_array_equal(target, p)
        np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-12)
        self.assertGreater(rotation[1, 0], 0)
        with self.assertRaises(ValueError):
            preview.advance(p, rotation, action, self.config, 0.2)

    def test_release_to_arm_and_stale_stop(self):
        gate = preview.MouseGate(deadzone=0)
        stamp = 1_000_000_000
        sample = preview.MouseSample(np.ones(6), (True, False), stamp, stamp)
        _, action, reason = gate.select(sample, stamp)
        self.assertEqual(reason, "release_button_to_arm")
        np.testing.assert_array_equal(action, np.zeros(6))
        gate.select(preview.MouseSample(np.zeros(6), (False, False), stamp, stamp), stamp)
        _, action, reason = gate.select(sample, stamp)
        self.assertEqual(reason, "held")
        _, action, reason = gate.select(sample, stamp + 200_000_000)
        self.assertEqual(reason, "stale_motion")
        np.testing.assert_array_equal(action, np.zeros(6))


if __name__ == "__main__":
    unittest.main()
