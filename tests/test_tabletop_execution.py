"""Fault-injection tests. All robot subprocess calls are mocked or forbidden."""

import contextlib
import copy
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from tabletop_pick.reference import completion_check, segment_fields

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/fr3_reference_step.py'
spec = importlib.util.spec_from_file_location('reference_step_cli', SCRIPT)
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


def snapshot():
    pose = np.eye(4)
    pose[:3, 3] = [.35, .5, .35]
    arm = dict(ok=True, has_errors=False, robot_mode=1, O_T_EE=pose.flatten(order='F').tolist(),
               F_T_EE=np.eye(4).flatten(order='F').tolist(), q=[0.] * 7, dq=[0.] * 7,
               F_x_Cee=[0.] * 3, F_x_Cload=[0.] * 3, I_ee=[0.] * 9, I_load=[0.] * 9,
               m_ee_kg=.73, m_load_kg=0.)
    return dict(arm=arm, gripper=dict(ok=True, is_grasped=False, width_m=.079))


class AcceptanceTests(unittest.TestCase):
    def test_error_mode_pose_drift_width_and_tool_changes_block_completion(self):
        before = snapshot()
        self.assertTrue(completion_check(before, copy.deepcopy(before), before['arm']['O_T_EE'])['ok'])
        for field, value in [('robot_mode', 5), ('has_errors', True), ('dq', [.02] * 7),
                             ('m_load_kg', .1)]:
            after = copy.deepcopy(before)
            after['arm'][field] = value
            self.assertFalse(completion_check(before, after, before['arm']['O_T_EE'])['ok'])
        after = copy.deepcopy(before)
        after['arm']['O_T_EE'][12] += .004
        self.assertFalse(completion_check(before, after, before['arm']['O_T_EE'])['ok'])
        after = copy.deepcopy(before)
        after['gripper']['width_m'] -= .01
        self.assertFalse(completion_check(before, after, before['arm']['O_T_EE'])['ok'])

    def test_invalid_floor_and_oversized_translation_rejected(self):
        arm = snapshot()['arm']
        with self.assertRaisesRegex(ValueError, 'finite'):
            segment_fields(arm, arm['O_T_EE'], float('nan'))
        target = arm['O_T_EE'].copy()
        target[12] += .026
        with self.assertRaisesRegex(ValueError, '25 mm'):
            segment_fields(arm, target, .2)


class CliTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.state = snapshot()
        reference = self.root / 'reference'
        reference.mkdir()
        (reference / 'robot_after.json').write_text(json.dumps(self.state))
        self.saved = self.root / 'state.json'
        self.saved.write_text(json.dumps(self.state))
        target = self.state['arm']['O_T_EE'].copy()
        target[14] += .002
        self.plan = self.root / 'plan.json'
        self.plan.write_text(json.dumps(dict(start=self.state['arm']['O_T_EE'],
            reference_capture=str(reference), minimum_ee_z_m=.3,
            waypoints=[dict(target=target), dict(target=target)])))
        self.args = ['--plan', str(self.plan), '--index', '0']

    def test_offline_mode_only_runs_native_check_and_marks_request_non_executable(self):
        calls = []

        def offline_only(command, **kwargs):
            calls.append(command)
            self.assertEqual(Path(command[0]).name, 'fr3_move_segment')
            self.assertEqual(command[1], '--check')
            self.assertIn('reviewed 0\n', Path(command[2]).read_text())
            return subprocess.CompletedProcess(command, 0, '{"ok":true}', '')

        with patch.dict('os.environ', {}, clear=True), patch.object(cli.subprocess, 'run', offline_only), \
                patch.object(cli.subprocess, 'Popen', side_effect=AssertionError('Motion forbidden')), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(self.args + ['--state-json', str(self.saved)]), 0)
        self.assertEqual(len(calls), 1)
        self.assertFalse(list(self.root.glob('completed-*.json')))
        self.assertFalse(list(self.root.glob('attempted-*.json')))

    def test_no_source_or_conflicting_sources_rejected_before_subprocess(self):
        for extra in ([], ['--execute', '--state-json', str(self.saved)]):
            with patch.object(cli.subprocess, 'run', side_effect=AssertionError('No connection')), \
                    contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                cli.main(self.args + extra)

    def test_missing_predecessor_and_existing_attempt_block_before_connection(self):
        with patch.dict('os.environ', {'FR3_ROBOT_HOST': 'mock-only.invalid'}), \
                patch.object(cli.subprocess, 'run', side_effect=AssertionError('No connection')):
            with self.assertRaisesRegex(ValueError, 'Previous segment'):
                cli.main(['--plan', str(self.plan), '--index', '1', '--execute'])
            (self.root / 'attempted-00.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'already attempted'):
                cli.main(self.args + ['--execute'])

    def test_attempt_claim_survives_process_start_failure(self):
        def fake_run(command, **kwargs):
            data = self.state if Path(command[0]).name == 'fr3_read_state' else {'ok': True}
            return subprocess.CompletedProcess(command, 0, json.dumps(data), '')

        with patch.dict('os.environ', {'FR3_ROBOT_HOST': 'mock-only.invalid'}), \
                patch.object(cli.subprocess, 'run', fake_run), \
                patch.object(cli.subprocess, 'Popen', side_effect=OSError('Injected spawn failure')), \
                contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(OSError, 'Injected'):
                cli.main(self.args + ['--execute'])
            with self.assertRaisesRegex(ValueError, 'already attempted'):
                cli.main(self.args + ['--execute'])
        self.assertTrue((self.root / 'attempted-00.json').exists())
        self.assertFalse((self.root / 'completed-00.json').exists())


if __name__ == '__main__':
    unittest.main()
