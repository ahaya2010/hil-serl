"""Insertion-only reward, terminal boundaries and human-label split checks."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'serl_robot_infra'))
from luoshi_env.visual_reward import (
    InsertionRewardGate, classifier_split, complete_insertion_ranges,
    insertion_reward_trace, validate_ranges,
)


class InsertionRewardTests(unittest.TestCase):
    def test_strict_threshold_and_single_terminal_reward(self):
        gate = InsertionRewardGate()
        self.assertEqual(gate.update(.85), 0)
        self.assertFalse(gate.terminated)
        self.assertEqual(gate.update(.85001), 1)
        self.assertTrue(gate.terminated)
        self.assertEqual(gate.update(.99), 0)
        self.assertEqual(gate.update(.1), 0)
        self.assertFalse(InsertionRewardGate().terminated)
        for invalid in [float('nan'), float('inf'), -.01, 1.01]:
            with self.assertRaises(ValueError):
                InsertionRewardGate().update(invalid)

    def test_no_withdrawal_transitions_or_terminal_bootstrap(self):
        probabilities = [.1, .85, .91, .98, .02]
        trace = insertion_reward_trace(probabilities)
        self.assertEqual(trace, dict(stop_exclusive=3, rewards=[0., 0., 1.],
                                     dones=[False, False, True], masks=[1., 1., 0.]))
        self.assertEqual(len(probabilities), 5)
        self.assertIsNone(insertion_reward_trace([.1, .85, .2]))

    def test_single_class_episodes_are_usable_without_leakage(self):
        entries = [dict(episode_id=str(i), ranges=[dict(start=0, end=3,
                    label='inserted' if i < 6 else 'not_inserted')]) for i in range(12)]
        groups = classifier_split(entries)
        self.assertEqual(groups, classifier_split(entries))
        ids = [e['episode_id'] for group in groups.values() for e in group]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(set(ids), {str(i) for i in range(12)})
        for group in groups.values():
            self.assertEqual({r['label']=='inserted' for e in group for r in e['ranges']}, {False, True})
        with self.assertRaises(ValueError):
            classifier_split([dict(episode_id=str(i), ranges=[dict(start=0, end=3, label='inserted')]) for i in range(12)])

    def test_new_and_legacy_negative_labels(self):
        validate_ranges([dict(start=0, end=2, label='not_inserted'),
                         dict(start=2, end=4, label='clear'),
                         dict(start=4, end=6, label='inserted')], 6)

    def test_exhaustive_positives_and_complement_cover_each_frame_once(self):
        original = [dict(start=4, end=6, label='inserted'),
                    dict(start=1, end=3, label='inserted')]
        effective = complete_insertion_ranges(original, 8)
        labels = [None] * 8
        for interval in effective:
            for i in range(interval['start'], interval['end']):
                self.assertIsNone(labels[i])
                labels[i] = int(interval['label'] == 'inserted')
        self.assertEqual(labels, [0, 1, 1, 0, 1, 1, 0, 0])
        self.assertEqual(original[0]['start'], 4)
        self.assertEqual(complete_insertion_ranges([], 3),
                         [dict(start=0, end=3, label='not_inserted')])
        self.assertEqual(complete_insertion_ranges([dict(start=0, end=3, label='inserted')], 3),
                         [dict(start=0, end=3, label='inserted')])
        with self.assertRaises(ValueError):
            complete_insertion_ranges([dict(start=0, end=4, label='inserted')], 3)

    def test_two_whole_validation_episodes_without_hidden_test_split(self):
        entries = [dict(episode_id=str(i), ranges=complete_insertion_ranges(
            [dict(start=1, end=3, label='inserted')], 5)) for i in range(14)]
        groups = classifier_split(entries, validation_episodes=2, test_episodes=0)
        self.assertEqual(set(groups), {'train', 'validation'})
        self.assertEqual(len(groups['train']), 12)
        self.assertEqual(len(groups['validation']), 2)
        self.assertFalse({e['episode_id'] for e in groups['train']} &
                         {e['episode_id'] for e in groups['validation']})


if __name__ == '__main__':
    unittest.main()
