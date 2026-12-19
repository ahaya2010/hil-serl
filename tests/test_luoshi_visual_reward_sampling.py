import copy
import unittest

import numpy as np

from luoshi_env.visual_reward_sampling import negative_pools, sample_balanced, sampling_config
from luoshi_env.visual_reward_training import check_resume_contract


class SamplingTests(unittest.TestCase):
    def test_windows_do_not_cross_episodes_or_relabel_positives(self):
        ids = ['a'] * 250 + ['b'] * 250
        steps = np.tile(np.arange(250), 2)
        labels = np.zeros(500)
        labels[20:30] = 1
        labels[80:90] = 1
        ranges = {'a': [dict(start=20, end=30, label='inserted'),
                        dict(start=80, end=90, label='inserted')], 'b': []}
        hard, ordinary = negative_pools(ids, steps, labels, ranges, 100)
        np.testing.assert_array_equal(hard, np.r_[0:20, 30:80])
        self.assertFalse(set(hard) & set(ordinary))
        self.assertEqual(len(hard) + len(ordinary), 480)
        self.assertTrue(set(range(250, 500)).issubset(ordinary))

    def test_exact_100_step_boundary(self):
        hard, _ = negative_pools(['a'] * 300, np.arange(300), np.zeros(300),
                                {'a': [dict(start=200, end=220, label='inserted')]}, 100)
        np.testing.assert_array_equal(hard, np.arange(100, 200))

    def test_batch_ratio_and_legacy_stream(self):
        pos = np.arange(10)
        hard, ordinary = np.arange(10, 20), np.arange(20, 100)
        neg = np.r_[hard, ordinary]
        rng = np.random.default_rng(44)
        for _ in range(100):
            idx = sample_balanced(rng, pos, neg, hard, ordinary, 32, .5)
            self.assertEqual(np.isin(idx, pos).sum(), 16)
            self.assertEqual(np.isin(idx, hard).sum(), 8)
            self.assertEqual(np.isin(idx, ordinary).sum(), 8)
        rng = np.random.default_rng(44)
        old = np.random.default_rng(44)
        for _ in range(10):
            np.testing.assert_array_equal(sample_balanced(rng, pos, neg, hard, ordinary, 32, 0),
                                          np.r_[old.choice(pos, 16), old.choice(neg, 16)])
        with self.assertRaises(ValueError):
            sample_balanced(rng, pos, neg, [], neg, 32, .5)

    def test_changed_sampling_cannot_silently_resume(self):
        names = ('groups', 'effective_ranges', 'commit_sha256', 'contract', 'image_keys',
                 'visual_history', 'negative_source', 'seed', 'frame_sampling', 'reward_rule')
        prior = {n: {} for n in names}
        prior.update(seed=44, reward_rule={'threshold': .85}, annotation_sha256={})
        meta = dict(kind='visual-inserted-classifier', contract={}, seed=44,
                    reward_threshold=.85, reward_comparison='>')
        new = copy.deepcopy(prior)
        new['training_sampling'] = sampling_config(100, .5)
        with self.assertRaises(ValueError):
            check_resume_contract(new, prior, meta, 32)


if __name__ == '__main__':
    unittest.main()
