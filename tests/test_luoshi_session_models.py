"""Batch inference lifecycle and explicit per-trial control boundaries."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from luoshi_env.policies import CheckpointPolicy
from luoshi_env.rollout_reset import continuous_rollout
from luoshi_env.session_models import SessionModels


class SessionModelTests(unittest.TestCase):
    def args(self):
        return SimpleNamespace(policy='checkpoint', checkpoint=Path('/test/checkpoint'),
                               reward_acceptance=Path('/test/acceptance'))

    def test_models_loaded_once_and_reset_has_no_learned_policy(self):
        models = SessionModels()
        policy = Mock(info={'kind': 'bc'})
        hold = Mock(info={'kind': 'hold'})
        with patch('luoshi_env.policies.load_policy', side_effect=[policy, hold]) as load, \
                patch('luoshi_env.reward_inference.load_acceptance', return_value={'checkpoint': '/reward'}) as accept, \
                patch('luoshi_env.reward_inference.VisualInsertionModel') as reward:
            first = models.acquire(self.args(), {'contract': 1})
            reset = SimpleNamespace(policy='hold', checkpoint=None, reward_acceptance=None)
            self.assertEqual(models.acquire(reset, {'contract': 1}), (hold, None))
            self.assertEqual(models.acquire(self.args(), {'contract': 1}), first)
            policy.warmup.assert_called_once()
            self.assertEqual(policy.begin_episode.call_count, 2)
            self.assertEqual(load.call_count, 2)  # One checkpoint plus one cheap hold.
            accept.assert_called_once()
            reward.assert_called_once()

    def test_history_cleared_without_discarding_weights_or_rng(self):
        policy = CheckpointPolicy.__new__(CheckpointPolicy)
        policy.history = SimpleNamespace(frames=[1, 2, 3])
        policy.last_raw = policy.current_observation = {'old': 1}
        policy.agent = object()
        policy.sampling_key = object()
        agent, rng = policy.agent, policy.sampling_key
        policy.begin_episode()
        self.assertEqual(policy.history.frames, [])
        self.assertIsNone(policy.last_raw)
        self.assertIsNone(policy.current_observation)
        self.assertIs(policy.agent, agent)
        self.assertIs(policy.sampling_key, rng)

    def test_failed_warmup_is_not_cached(self):
        policy = Mock()
        policy.warmup.side_effect = RuntimeError('compile failed')
        models = SessionModels()
        with patch('luoshi_env.policies.load_policy', return_value=policy):
            with self.assertRaisesRegex(RuntimeError, 'compile failed'):
                models.acquire(self.args(), {})
        self.assertFalse(models.policies)

    def run_batch(self, key='y', reset_ok=True, confirm=True):
        calls = []
        with TemporaryDirectory() as directory:
            root = Path(directory)
            args = SimpleNamespace(output=root, mode='online', policy='checkpoint',
                checkpoint=Path('/test/model'), reward_acceptance=None, purpose='task',
                max_episodes=2, reset_seconds=15, buffers=root/'replay')
            def recorder(a, config):
                calls.append(a)
                a.output.mkdir(parents=True)
                reset = a.purpose == 'reset'
                report = dict(status='passed', outcome='success' if key=='y' else 'failure',
                    termination_key=None if reset else key, export_committed=not reset,
                    termination_reason='automatic_retreat_complete' if reset_ok else 'cancelled',
                    children={'robot:left': {'cleanup_confirmed': True}})
                (a.output/'report.json').write_text(json.dumps(report))
                return 0
            result = continuous_rollout(args, {'task_objective': 'insertion_only', 'arm_order': ['left']},
                                        recorder=recorder, confirm=lambda: confirm)
            return result, calls

    def test_two_trials_require_fresh_start_and_separate_reset(self):
        result, calls = self.run_batch()
        self.assertEqual(result, 0)
        self.assertEqual([a.purpose for a in calls], ['task', 'reset', 'task', 'reset'])
        for a in calls[::2]:
            self.assertFalse(a.auto_start)
            self.assertFalse(a.auto_retreat)
            self.assertEqual(a.policy, 'checkpoint')
        for a in calls[1::2]:
            self.assertEqual(a.policy, 'hold')
            self.assertIsNone(a.checkpoint)
            self.assertIsNone(a.buffers)

    def test_q_declined_failure_and_cancelled_reset_stop_loop(self):
        for kwargs, count, expected in [(dict(key='q'), 1, 0),
                                         (dict(key='f', confirm=False), 1, 0),
                                         (dict(reset_ok=False), 2, 1)]:
            code, calls = self.run_batch(**kwargs)
            self.assertEqual(len(calls), count)
            self.assertEqual(code, expected)

    def test_two_synthetic_rollouts_load_once_and_export_only_tasks(self):
        from luoshi_env.policies import HoldPolicy
        from luoshi_env.session_config import ROOT, load

        class FixturePolicy(HoldPolicy):
            def __init__(self, task):
                super().__init__(task, 'bc')
                self.loads = self.starts = 0

            def warmup(self):
                self.loads += 1

            def begin_episode(self):
                self.starts += 1

            def propose(self, obs):
                return np.zeros(6, np.float32)

        with TemporaryDirectory() as directory:
            root = Path(directory)
            config_path = ROOT/'configs/luoshi_session/insertion-v5.example.json'
            config = load(config_path)
            args = SimpleNamespace(output=root, mode='online', policy='checkpoint',
                checkpoint=root/'fixture', reward_acceptance=None, purpose='task',
                max_episodes=2, reset_seconds=15, buffers=root/'replay',
                backend='synthetic', scripted=True, mouse_path=None, config=config_path,
                sdk_root=ROOT/'unused-sdk', ending='success', seconds=10,
                compress_raw=False, policy_sampling='deterministic', evaluation=True)
            loaded = []
            def factory(kind, checkpoint, task, *unused, **kwargs):
                if kind == 'checkpoint':
                    loaded.append(FixturePolicy(task))
                    return loaded[-1]
                return HoldPolicy(task, kind)
            with patch('luoshi_env.policies.load_policy', side_effect=factory):
                self.assertEqual(continuous_rollout(args, config), 0)
            self.assertEqual(len(loaded), 1)
            self.assertEqual((loaded[0].loads, loaded[0].starts), (1, 2))
            self.assertEqual(len(list((root/'replay/commits').glob('*.json'))), 2)
            for path in (root/'resets').glob('*/report.json'):
                self.assertFalse(json.loads(path.read_text())['export_committed'])


if __name__ == '__main__':
    unittest.main()
