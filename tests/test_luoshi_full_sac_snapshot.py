import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from luoshi_env.episodes import digest
from luoshi_env.full_sac_snapshot import extend_training_snapshot, training_group

spec = importlib.util.spec_from_file_location('queue_experiment',
    Path(__file__).resolve().parents[1]/'scripts/queue_luoshi_offline_experiment.py')
queue = importlib.util.module_from_spec(spec)
spec.loader.exec_module(queue)


class FullSnapshotTests(unittest.TestCase):
    def test_pool_assignment_excludes_aborts_and_keeps_failed_demo_out_of_experts(self):
        self.assertEqual(training_group('demo', 'success'), 'demo_train')
        self.assertEqual(training_group('demo', 'failure'), 'failure_train')
        self.assertEqual(training_group('online', 'success'), 'online_success_train')
        self.assertEqual(training_group('online', 'failure'), 'failure_train')
        self.assertIsNone(training_group('online', 'aborted'))

    def test_protected_episode_cannot_be_added(self):
        split = dict(groups=dict(demo_train=['d'], demo_validation=['v']), commit_sha256={})
        document = dict(status='prepared', contract_sha256=digest({}),
            base_split_sha256=digest(split), protected_episode_ids=['held'],
            additional_episodes=[dict(episode='held', group='online_success_train')])
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)/'snapshot.json'; p.write_text(json.dumps(document))
            with self.assertRaisesRegex(ValueError, 'held-out'):
                extend_training_snapshot(p, directory, {}, split, {}, {})

    def test_extension_keeps_validation_and_records_new_hash(self):
        split = dict(groups=dict(demo_train=['d'], demo_validation=['v']), commit_sha256={})
        row = dict(dones=True)
        entry = dict(episode='new', group='online_success_train', commit_sha256='sha',
                     prefix={}, training_ranges={}, rows=1)
        document = dict(status='prepared', contract_sha256=digest({}), base_split_sha256=digest(split),
            protected_episode_ids=['v'], additional_episodes=[entry], summary={})
        groups, terminals = dict(demo_validation=[row]), {}
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)/'snapshot.json'; p.write_text(json.dumps(document))
            with patch('luoshi_env.full_sac_snapshot.load_rows', return_value=(
                    dict(mode='online', final=dict(outcome='success')), [row])), \
                 patch('luoshi_env.full_sac_snapshot.prepare_rows', return_value=[row]):
                extended, _ = extend_training_snapshot(p, directory, {}, split, groups, terminals)
        self.assertEqual(extended['groups']['demo_validation'], ['v'])
        self.assertEqual(groups['demo_validation'], [row])
        self.assertEqual(extended['commit_sha256']['new'], 'sha')
        self.assertNotIn('online_success_train', split['groups'])

    def test_queue_requires_successful_complete_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertEqual(queue.prerequisite_state(root), 'waiting')
            result = root/'process-result.json'
            result.write_text(json.dumps(dict(status='failed', exit_code=1)))
            self.assertEqual(queue.prerequisite_state(root), 'blocked_predecessor_failed')
            result.write_text(json.dumps(dict(status='completed', exit_code=0)))
            (root/'training').mkdir()
            progress = root/'training/progress.json'
            progress.write_text(json.dumps(dict(status='completed', step=50, target=200000)))
            self.assertEqual(queue.prerequisite_state(root), 'blocked_predecessor_incomplete')
            progress.write_text(json.dumps(dict(status='completed', step=200000, target=200000)))
            self.assertEqual(queue.prerequisite_state(root), 'ready')

    def test_queue_launches_once_and_runs_summary_after_training(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            parent, output = root/'first', root/'second'
            (parent/'training').mkdir(parents=True)
            output.mkdir()
            (parent/'process-result.json').write_text(json.dumps(dict(status='completed', exit_code=0)))
            (parent/'training/progress.json').write_text(json.dumps(dict(
                status='completed', step=200000, target=200000)))
            plan = dict(cwd=str(output), predecessor=str(parent), pinned_sha256={},
                command=[sys.executable, '-c', "from pathlib import Path; Path('training').mkdir()"],
                summary_command=[sys.executable, '-c', "from pathlib import Path; assert Path('training').exists(); Path('summary-ok').touch()"])
            path = output/'queue-plan.json'; path.write_text(json.dumps(plan))
            result = subprocess.run([sys.executable, str(Path(queue.__file__)), '--plan', str(path)],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue((output/'summary-ok').exists())
            self.assertEqual(json.loads((output/'queue-status.json').read_text())['status'], 'completed')
            repeated = subprocess.run([sys.executable, str(Path(queue.__file__)), '--plan', str(path)],
                                      capture_output=True, text=True)
            self.assertNotEqual(repeated.returncode, 0)
