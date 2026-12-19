"""Regression checks for P7 statistics, seed isolation and intervention detection."""

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

SPEC = importlib.util.spec_from_file_location('evaluate_usb_p7', Path(__file__).resolve().parents[1]/'scripts/evaluate_usb_p7.py')
evaluation = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(evaluation)
RUN_SPEC = importlib.util.spec_from_file_location('run_usb_p7', Path(__file__).resolve().parents[1]/'scripts/run_usb_p7.py')
runner = importlib.util.module_from_spec(RUN_SPEC)
with patch.dict(sys.modules, {'evaluate_usb_p7': evaluation}):
    RUN_SPEC.loader.exec_module(runner)


class P7Tests(unittest.TestCase):
    def test_zero_success_has_nonzero_upper_confidence_bound(self):
        low, high = evaluation.wilson(0, 100)
        self.assertAlmostEqual(low, 0)
        self.assertAlmostEqual(high, .0369934982)
        low, high = evaluation.wilson(100, 100)
        self.assertAlmostEqual(low, .9630065018)
        self.assertAlmostEqual(high, 1)

    def test_seed_overlap_rejected_at_range_boundary(self):
        for seeds, excluded, ranges in [([1, 1], [], []), ([2], [2], []), ([10], [], [(0, 10)])]:
            with self.assertRaises(ValueError):
                evaluation.validate_seeds(seeds, excluded, ranges)
        evaluation.validate_seeds([11, 12], [2], [(0, 10)])

    def test_exceptions_stay_in_denominator_and_failures_are_distinct(self):
        rows = [dict(succeed=reason == 'success', reason=reason, peak_force_N=None,
                     sim_seconds=1., intervention_steps=0)
                for reason in ('success', 'exception', 'workspace_or_joint_limit', 'stagnation', 'time_limit')]
        result = evaluation.summarize(rows)
        self.assertEqual(result['episodes'], 5)
        for key in ('success_rate', 'exception_rate', 'workspace_limit_rate', 'stall_rate', 'timeout_rate'):
            self.assertEqual(result[key], .2)
        self.assertEqual(result['successful_sim_seconds_mean'], 1.)

    def test_intervention_is_rejected_and_recorded_as_failure(self):
        class Environment:
            local_episode_steps = 1
            randomization = {}
            physics = SimpleNamespace(data=SimpleNamespace(time=0.))

            def reset(self, seed):
                return {'state': np.zeros(19), 'wrist_1': np.zeros((1, 2, 2, 3), np.uint8),
                        'wrist_2': np.zeros((1, 2, 2, 3), np.uint8)}, {}

            def step(self, action):
                return None, 0., True, False, {'intervention_source': 'scripted'}

        with tempfile.TemporaryDirectory() as directory:
            row = evaluation.evaluate_episode(Environment(), {'kind': 'random'}, {}, 2, Path(directory), False)
        self.assertFalse(row['succeed'])
        self.assertEqual(row['reason'], 'exception')
        self.assertEqual(row['intervention_steps'], 1)
        self.assertIn('Intervention detected', row['traceback'])

    def test_controller_resume_preserves_completed_results(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'protocol.json').write_text('{}')
            (root/'bindings.json').write_text('{}')
            output = root/'L1'/'random'
            output.mkdir(parents=True)
            report = dict(status='completed', policy='random',
                          protocol_sha256=evaluation.sha256(root/'protocol.json'),
                          bindings_sha256=evaluation.sha256(root/'bindings.json'))
            (output/'report.json').write_text(json.dumps(report))
            with patch.object(runner.subprocess, 'run') as launch:
                result = runner.run_phase(root, {'policies': {'random': {}}}, 'L1', 1, resume=True)
                self.assertEqual(result, {'random': 0})
                launch.assert_not_called()
            (root/'bindings.json').write_text('{"changed":true}')
            with self.assertRaises(ValueError):
                runner.run_phase(root, {'policies': {'random': {}}}, 'L1', 1, resume=True)


if __name__ == '__main__':
    unittest.main()
