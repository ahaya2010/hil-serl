import tempfile
from pathlib import Path
import json
import unittest

import gymnasium as gym
import numpy as np

from nubelax_sim.reward import ClassifierRewardWrapper, load_classifier_reward, load_classifier_for_evaluation


class FakeTask(gym.Env):
    observation_space = gym.spaces.Box(0,1,(1,),dtype=np.float32)
    action_space = gym.spaces.Box(-1,1,(1,),dtype=np.float32)

    def reset(self, **kwargs):
        self.steps = 0
        return np.zeros(1,np.float32), {'succeed':False}

    def step(self, action):
        self.steps += 1
        return np.zeros(1,np.float32), 0., self.steps == 3, False, {
            'succeed':False, 'termination_reason':'force_limit' if self.steps == 3 else 'running',
            'masks': float(self.steps != 3)}


class RewardTests(unittest.TestCase):
    def test_unqualified_evaluation_is_restricted_to_mujoco(self):
        with self.assertRaises(ValueError):
            load_classifier_for_evaluation(FakeTask(), 'unused')

    def test_history_is_causal_and_cleared_at_reset(self):
        class StateTask(FakeTask):
            def reset(self, **kwargs):
                self.steps = 0
                return {'state': np.zeros((1, 19), np.float32)}, {'succeed': False}

            def step(self, action):
                _, r, t, tr, info = super().step(action)
                return {'state': np.full((1, 19), self.steps, np.float32)}, r, t, tr, info

        observed = []
        def predict(obs):
            self.assertEqual(set(obs), {'state'})
            observed.append(obs['state'].copy())
            return .1
        env = ClassifierRewardWrapper(StateTask(), predict, .8, 'test', state_history=3)
        obs, _ = env.reset()
        self.assertEqual(obs['state'].shape, (1, 19))
        env.step(np.zeros(1))
        env.step(np.zeros(1))
        np.testing.assert_array_equal(observed[-1][:, 0], [0, 1, 2])
        env.reset()
        np.testing.assert_array_equal(observed[-1], np.zeros((3, 19)))

    def test_false_positive_rewards_once_without_changing_physical_termination(self):
        env = ClassifierRewardWrapper(FakeTask(), lambda obs:.9, .8, 'frozen-test')
        env.reset()
        for index in range(3):
            _,r,t,tr,info = env.step(np.zeros(1))
            self.assertEqual(r, float(index == 0))
            self.assertEqual(t, index == 2)
            self.assertFalse(tr)
            self.assertFalse(info['succeed'])
            self.assertTrue(info['classifier_oracle_disagreement'])
            self.assertEqual(info['oracle_reward'],0)
            self.assertEqual(info['masks'],float(index != 2))
        env.reset()
        self.assertEqual(env.step(np.zeros(1))[1],1)

    def test_invalid_prediction_raises(self):
        env = ClassifierRewardWrapper(FakeTask(), lambda obs:float('nan'), .8, 'test')
        with self.assertRaises(FloatingPointError):
            env.reset()

    def test_missing_or_failed_classifier_never_falls_back(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                load_classifier_reward(FakeTask(), directory)
            Path(directory,'report.json').write_text(json.dumps({'status':'passed','learned_reward_ready':False}))
            with self.assertRaises(ValueError):
                load_classifier_reward(FakeTask(),directory)


if __name__ == '__main__':
    unittest.main()
