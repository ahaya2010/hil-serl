import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from luoshi_env.sac_data import BalancedReplaySampler, load_split_snapshot, sample
from luoshi_env.sac_evaluation import terminal_records


def row(pool, index, terminal, reward=0):
    return dict(pool=pool, dones=terminal, masks=float(not terminal), rewards=reward,
                infos=dict(episode_id=pool+str(index), step=index))


class TerminalSamplingTests(unittest.TestCase):
    def setUp(self):
        self.pools = {name: [row(name, i, i < 2, float(i == 0)) for i in range(20)]
                      for name in ('human', 'online')}

    def test_exact_pool_and_terminal_quotas(self):
        sampler = BalancedReplaySampler(self.pools, 16, .25)
        rng = np.random.default_rng(43)
        for _ in range(100):
            rows = sampler.sample(rng)
            for name in self.pools:
                group = [r for r in rows if r['pool'] == name]
                self.assertEqual(len(group), 8)
                self.assertEqual(sum(r['dones'] for r in group), 2)

    def test_zero_preserves_original_seeded_sample(self):
        old = sample(self.pools, 16, np.random.default_rng(43))
        new = BalancedReplaySampler(self.pools, 16).sample(np.random.default_rng(43))
        self.assertEqual(old, new)

    def test_empty_stratum_stays_in_same_pool(self):
        self.pools['human'] = [row('human', 0, False)]
        rows = BalancedReplaySampler(self.pools, 16, .25).sample(np.random.default_rng(0))
        self.assertEqual(sum(r['pool'] == 'human' for r in rows), 8)
        self.assertEqual(sum(r['dones'] for r in rows), 2)

    def test_refresh_after_capacity_replacement(self):
        sampler = BalancedReplaySampler(self.pools, 16, .25)
        self.pools['online'][:] = [row('online-new', i, i < 2) for i in range(20)]
        sampler.refresh(self.pools)
        rows = sampler.sample(np.random.default_rng(1))
        self.assertEqual(sum(r['pool'] == 'online-new' for r in rows), 8)

    def test_invalid_fraction_and_quota(self):
        for fraction in (-.1, 1.1, .2):
            with self.assertRaises(ValueError):
                BalancedReplaySampler(self.pools, 16, fraction)

    def test_terminals_deduplicated_across_training_pools(self):
        overlap = self.pools['human'][0]
        self.pools['online'].append(overlap)
        self.pools.update(validation=[row('val', 0, True, 1)], online_validation=[])
        result = terminal_records(self.pools)
        self.assertEqual(len(result['train_success']), 2)
        self.assertEqual(len(result['train_failure']), 2)
        self.assertEqual(len(result['validation_success']), 1)
        self.pools['validation'][0]['masks'] = 1
        with self.assertRaises(ValueError):
            terminal_records(self.pools)

    def test_snapshot_rejects_bc_validation_in_training(self):
        bc = dict(contract={}, state_sha256='bc', training_data=dict(frozen_split=dict(
            validation_episode_ids=['v'], test_episode_ids=['t'])))
        metadata = dict(contract={}, initialization=dict(parent_sha256='bc'), training_data=dict(
            demo_train=['v'], online_train=['o'], demo_validation=[], online_validation=[], demo_test=['t']))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'metadata.json'
            path.write_text(json.dumps(metadata))
            with self.assertRaisesRegex(ValueError, 'held-out'):
                load_split_snapshot(path, bc, directory)


if __name__ == '__main__':
    unittest.main()
