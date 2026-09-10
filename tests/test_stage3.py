"""Real MuJoCo/EGL checks; no display, robot or manual input."""

import os
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import unittest
from unittest.mock import patch
import numpy as np

from nubelax.sim_env import NubelaXSimEnv, scripted_action


class SimulationTests(unittest.TestCase):
    def setUp(self):
        self.env = NubelaXSimEnv()

    def tearDown(self):
        self.env.close()

    def test_schema_does_not_construct_physics_or_renderer(self):
        import mujoco
        with patch.object(mujoco, "MjData", side_effect=AssertionError("Physics construction")):
            env = NubelaXSimEnv(spec_only=True)
            self.assertEqual(env.action_space.shape, (6,))
            with self.assertRaises(RuntimeError):
                env.reset()
            env.close()

    def test_seed_and_dual_view_contract(self):
        first, info = self.env.reset(seed=9)
        second, repeated = self.env.reset(seed=9)
        self.assertEqual(info["randomization"], repeated["randomization"])
        for key in first:
            np.testing.assert_array_equal(first[key], second[key])
        self.assertTrue(self.env.observation_space.contains(first))
        for key in ("wrist_1", "wrist_2"):
            self.assertGreater(first[key].std(), 15)
        self.assertFalse(np.array_equal(first["wrist_1"], first["wrist_2"]))

    def test_expert_succeeds_across_delays(self):
        for delay in (0, 1, 2):
            obs, _ = self.env.reset(seed=delay + 2, options={"randomization": {"delay_steps": delay}})
            initial = obs["wrist_1"].copy()
            for _ in range(self.env.max_episode_steps):
                obs, reward, term, trunc, info = self.env.step(scripted_action(obs))
                self.assertTrue(np.isfinite(obs["state"]).all())
                if term or trunc:
                    break
            self.assertEqual(reward, 1, info)
            self.assertGreaterEqual(info["insertion_depth_m"], self.env.success_depth)
            self.assertFalse(np.array_equal(initial, obs["wrist_1"]))
            with self.assertRaises(RuntimeError):
                self.env.step(np.zeros(6))

    def test_invalid_actions_leave_state_unchanged(self):
        self.env.reset(seed=0)
        before = self.env.data.qpos.copy()
        for action in ([0.] * 7, [np.nan] * 6, [np.inf] * 6):
            with self.assertRaises(ValueError):
                self.env.step(action)
        np.testing.assert_array_equal(before, self.env.data.qpos)

    def test_collision_force_stops_motion(self):
        self.env.force_limit = 0.1
        obs, _ = self.env.reset(seed=0, options={"randomization": {"delay_steps": 0}})
        for _ in range(80):
            obs, _, term, trunc, info = self.env.step([0, 0, -1, 0, 0, 0])
            if term or trunc:
                break
        self.assertEqual(info["termination_reason"], "force_limit")
        self.assertGreater(info["peak_force_n"], 0.1)
        self.assertGreater(obs["state"][0, 2], 0.04)

    def test_delay_and_time_limit(self):
        self.env.max_episode_steps = 3
        self.env.reset(seed=7, options={"randomization": {"delay_steps": 2}})
        for index in range(3):
            _, reward, term, trunc, info = self.env.step(np.ones(6) * 0.1)
            np.testing.assert_allclose(info["executed_action"], np.zeros(6) if index < 2 else np.ones(6)*0.1, atol=1e-6)
        self.assertEqual(reward, 0)
        self.assertFalse(term)
        self.assertTrue(trunc)
        self.assertEqual(info["termination_reason"], "time_limit")

    def test_pause_close_and_workspace_clipping(self):
        self.env.reset(seed=0)
        for _ in range(70):
            obs, _, term, trunc, info = self.env.step([100, 0, 0, 0, 0, 0])
            self.assertLessEqual(obs["state"][0, 0], self.env.upper[0] + 0.002)
            self.assertLessEqual(abs(info["executed_action"][0]), 1.00001)
            if term or trunc:
                break
        self.env.pause()
        with self.assertRaises(RuntimeError):
            self.env.step(np.zeros(6))
        self.env.close()
        with self.assertRaises(RuntimeError):
            self.env.reset()


if __name__ == "__main__":
    unittest.main(verbosity=2)
