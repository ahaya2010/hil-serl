import unittest
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np

from luoshi_env.critic_failure_data import failure_split, load_diagnostic_snapshot, prepare_rows
from luoshi_env.sac_data import BalancedReplaySampler


class CriticFailureDataTests(unittest.TestCase):
    def test_historical_holdouts_stay_held_out(self):
        old = dict(online_train=['f0'], online_validation=['f1'])
        train, held = failure_split(['f'+str(i) for i in range(12)], old)
        self.assertIn('f0', train)
        self.assertIn('f1', held)
        self.assertFalse(set(train) & set(held))
        self.assertEqual(len(train) + len(held), 12)
        self.assertEqual((train, held), failure_split(['f'+str(i) for i in range(12)], old))

    def test_failure_view_zeroes_reward_without_mutating_source(self):
        rows = [dict(rewards=1., dones=False, masks=1., infos=dict(
            episode_id='f', step=i, action_source='human')) for i in range(4)]
        view = prepare_rows(rows, dict(eligible=True, stop_exclusive=4,
            outcome='failure', reward_source='operator_failure'), {})
        self.assertEqual([r['rewards'] for r in view], [0.] * 4)
        self.assertEqual([r['dones'] for r in view], [False, False, False, True])
        self.assertEqual([r['masks'] for r in view], [1., 1., 1., 0.])
        self.assertEqual([r['rewards'] for r in rows], [1.] * 4)

    def test_failure_terminal_hold_keeps_real_terminal(self):
        rows = [dict(rewards=0., dones=False, masks=1., infos=dict(
            episode_id='f', step=0, action_source='human', input_recovery_hold=True))]
        result = prepare_rows(rows, dict(eligible=True, stop_exclusive=1,
            outcome='failure', reward_source='operator_failure'), {})
        self.assertTrue(result[0]['dones'])
        self.assertEqual(result[0]['masks'], 0.)

    def test_pool_balance_uniform_not_terminal_reservation(self):
        pools = {key: [dict(pool=key, dones=(i == 0)) for i in range(100)]
                 for key in ('human', 'online')}
        sampler = BalancedReplaySampler(pools, 16, 0.)
        rng = np.random.default_rng(43)
        nterm = 0
        for _ in range(1000):
            rows = sampler.sample(rng)
            self.assertEqual(sum(r['pool'] == 'human' for r in rows), 8)
            nterm += sum(r['dones'] for r in rows)
        self.assertLess(nterm, 250)
        self.assertGreater(nterm, 80)

    def test_resume_snapshot_does_not_read_test_set(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            split = dict(groups=dict(demo_train=['d'], demo_validation=['v'],
                         failure_train=['f'], failure_validation=['h'], demo_test=['test']),
                         commit_sha256={k: k for k in ('d', 'v', 'f', 'h', 'test')},
                         training_ranges={})
            audit, samples = [], []
            for group, ids in split['groups'].items():
                if group == 'demo_test':
                    continue
                for eid in ids:
                    audit.append(dict(episode=eid, group=group, rows=1, raw_rows=1,
                        prefix=dict(eligible=True, stop_exclusive=1, reward_source='test_fixture',
                                    outcome='success' if group.startswith('demo') else 'failure')))
                    samples.append(dict(episode=eid, step=0, group=group, terminal=True))
            for name, value in [('split.json', split), ('data-audit.json', audit),
                                ('candidate-samples.json', samples)]:
                (root / name).write_text(json.dumps(value))

            def fake_load(buffers, eid, sha, contract):
                self.assertNotEqual(eid, 'test')
                return {}, [dict(rewards=0., dones=True, masks=0.,
                    infos=dict(episode_id=eid, step=0, action_source='human'))]

            with patch('luoshi_env.critic_failure_data.load_rows', side_effect=fake_load) as reader:
                result = load_diagnostic_snapshot(root, root, {})
                self.assertEqual(reader.call_count, 4)
                self.assertEqual(len(result[-1]), 1)
                self.assertEqual(result[1]['failure_train'][0]['rewards'], 0.)
                self.assertEqual(result[1]['demo_train'][0]['rewards'], 1.)
                # A changed audit must not silently change training data.
                audit[0]['rows'] = 2
                (root / 'data-audit.json').write_text(json.dumps(audit))
                with self.assertRaisesRegex(ValueError, 'row count changed'):
                    load_diagnostic_snapshot(root, root, {})


if __name__ == '__main__':
    unittest.main()
