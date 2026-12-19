"""Fixed-table execution constraints and archival evidence; no hardware."""

import copy
import io
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest

import numpy as np

from luoshi_env.contract import contract, digest, load_config, validate_config
from luoshi_env.controls import InjectedKeys
from luoshi_env.data import episode_transitions
from luoshi_env.env import DualHILEnv
from luoshi_env.synthetic import SyntheticBackend

ROOT = Path(__file__).resolve().parents[1]


class TableLiveTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config(ROOT / 'configs/luoshi_dual_hil/synthetic.json')

    def table_config(self):
        value = copy.deepcopy(self.config)
        value.update(task_layout='table_fixed_left', table_top_z_m=.72,
                     task_version='luoshi-table_fixed_left-insert-v1')
        return value

    def test_layout_and_height_separate_data_contracts(self):
        table = self.table_config()
        validate_config(table)
        self.assertNotEqual(digest(contract(table)), digest(contract(self.config)))
        changed = copy.deepcopy(table)
        changed['table_top_z_m'] = .73
        self.assertNotEqual(digest(contract(table)), digest(contract(changed)))
        self.assertEqual(contract(table)['executed_action_mask'], [1] * 6 + [0] * 6)
        for update in ({'task_layout': 'typo'}, {'table_top_z_m': float('nan')}, {'table_top_z_m': None}):
            with self.assertRaises(ValueError):
                validate_config(dict(table, **update))

    def test_policy_and_two_mouse_commands_are_masked_before_receipts_and_storage(self):
        with tempfile.TemporaryDirectory() as temporary, redirect_stdout(io.StringIO()):
            config = self.table_config()
            config['output_dir'] = temporary
            config['teleop']['mouse_count'] = 2
            backend, keys = SyntheticBackend(config), InjectedKeys()
            env = DualHILEnv(config, backend=backend, keys=keys)
            initial_right = backend.states['right']['tcp_pose'].copy()
            try:
                keys.push('s')
                env.reset()
                keys.push('p')
                _, _, _, _, info = env.step(np.ones(12, np.float32) * .2)
                self.assertEqual(info['arm_sources'], {'left': 'policy', 'right': 'hold'})
                backend.mouse_action[:] = .4
                backend.buttons = {arm: (0, 1) for arm in ('left', 'right')}
                env.step(np.ones(12, np.float32) * .8)
                keys.push('y')
                env.step(np.ones(12, np.float32))
                np.testing.assert_array_equal(initial_right, backend.states['right']['tcp_pose'])
                session, _, rows = episode_transitions(env.last_episode, allow_synthetic=True)
                self.assertEqual(session['contract']['task_layout'], 'table_fixed_left')
                self.assertTrue(np.any(rows[0]['actions'][:6]))
                self.assertTrue(np.any(rows[1]['actions'][:6]))
                for row in rows:
                    self.assertFalse(np.any(row['actions'][6:]))
                    self.assertEqual(row['infos']['arm_sources']['right'], 'hold')
            finally:
                env.close()

    def test_reset_jog_uses_same_constraint(self):
        with tempfile.TemporaryDirectory() as temporary, redirect_stdout(io.StringIO()):
            config = self.table_config()
            config['output_dir'] = temporary
            config['teleop']['mouse_count'] = 2
            backend = SyntheticBackend(config)
            initial_right = backend.states['right']['tcp_pose'].copy()

            class JogKeys:
                count = 0

                def poll(self):
                    self.count += 1
                    if self.count == 2:
                        backend.mouse_action[:] = .4
                        backend.buttons = {arm: (0, 1) for arm in ('left', 'right')}
                    return ['r'] if self.count == 3 else []

                def close(self):
                    pass

            env = DualHILEnv(config, backend=backend, keys=JogKeys())
            try:
                env._jog()
                np.testing.assert_array_equal(initial_right, backend.states['right']['tcp_pose'])
                self.assertTrue(np.any(backend.states['left']['q']))
            finally:
                env.close()


if __name__ == '__main__':
    unittest.main()
