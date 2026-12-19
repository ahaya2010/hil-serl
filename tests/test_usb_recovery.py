"""Recovery reset coverage, training split isolation and resume semantics."""

import copy
import json
from pathlib import Path
import pickle
import tempfile
import unittest

import numpy as np

from nubelax_sim.episode_data import sha256
from nubelax_sim.recovery import load_recovery_replay, recovery_reset_options
from serl_launcher.utils.sim_online import check_resume


class RecoveryTests(unittest.TestCase):
    def test_six_case_coverage_and_repeatability(self):
        seen = set()
        for seed in range(818000000, 818000006):
            options = recovery_reset_options(seed)
            self.assertEqual(options, recovery_reset_options(seed))
            category = (seed // 2) % 3
            low, high = ((.002, .004), (.008, .012), (.018, .025))[category]
            radius = np.linalg.norm(options['tip_offset'][:2])
            self.assertTrue(low <= radius <= high)
            self.assertLessEqual(np.max(np.abs(options['orientation_offset'])), .035)
            seen.add((seed % 2, category))
        self.assertEqual(len(seen), 6)

    def test_prefill_ignores_heldout_and_rejects_changed_source(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'train.pkl'
            source.write_bytes(pickle.dumps([dict(dones=True, masks=1.)]))
            record = dict(episode_id='train', split='train', online_file='train.pkl',
                          online_sha256=sha256(source), steps=1)
            manifest = dict(status='passed', synthetic=True,
                            splits={'train':['train'], 'validation':['heldout'], 'test':[]},
                            episodes=[record, dict(episode_id='heldout', split='validation')])
            path = root / 'manifest.json'
            path.write_text(json.dumps(manifest))
            self.assertEqual(list(load_recovery_replay(path)), [[dict(dones=True, masks=1.)]])
            source.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                list(load_recovery_replay(path))

    def test_audit_checks_workspace_clipping_not_only_unit_bounds(self):
        from scripts.audit_sim_online import check_policy_action
        config = dict(hole_center=[0, 0, 0], workspace_low=[-1, -1, -1],
                      workspace_high=[1, 1, 1], action_scale=[.002]*3 + [.02]*3)
        state = np.zeros((1, 19), np.float32)
        state[0, 0] = .999
        row = dict(observations={'state': state}, actions=np.array([.5, 0, 0, 0, 0, 0]),
                   audit=dict(corrected=False, proposed_action=np.array([1, 0, 0, 0, 0, 0]),
                              reason='running', physical_substeps=50))
        check_policy_action(row, config)
        row['actions'][0] = 1.
        with self.assertRaises(AssertionError):
            check_policy_action(row, config)

    def test_resume_rejects_distribution_or_prefill_change(self):
        keys = ('seed','demo_sha256','reward_mode','intervention','reset_seed_base',
                'batch_size','capacity','cta_ratio','schema','task_config_sha256')
        config = dict.fromkeys(keys, 'same')
        config.update(start_actor_steps=300, start_updates=30, reset_distribution='recovery',
                      prefill_manifest_sha256='original')
        commit = dict(config=copy.deepcopy(config), actor_steps=300, updates=30)
        check_resume(config, commit)
        for key in ('reset_distribution','prefill_manifest_sha256'):
            with self.assertRaises(ValueError):
                check_resume(dict(config, **{key:'changed'}), commit)


if __name__ == '__main__':
    unittest.main()
