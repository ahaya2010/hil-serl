"""Learner integration at rollout boundaries; never open robot devices."""
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from luoshi_env.actor_learner import protocol
from luoshi_env.rollout_learner import prepare_learner_args, LearnerModels, LearnerRecorder


class RolloutLearnerTests(unittest.TestCase):
    def fixture(self, root):
        identity = protocol({'kind': 'sac'}, {'camera': 'wrist'}, 'classifier')
        ready = dict(identity=identity, checkpoint=str(root/'bootstrap'),
                     buffers=str(root/'replay'), watch_replay=True,
                     trainer_port=5598, broadcast_port=5599)
        (root/'ready.json').write_text(json.dumps(ready))
        args = SimpleNamespace(learner_output=root, learner_host='127.0.0.1',
            output=root/'actor', buffers=root/'replay', checkpoint=root/'old-bc',
            policy='checkpoint', reward_acceptance=None, purpose='task')
        prepare_learner_args(args)
        return args

    def test_bootstrap_from_service_and_manual_loader_required(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = self.fixture(root)
            self.assertEqual(args.checkpoint, root/'bootstrap')
            ready = json.loads((root/'ready.json').read_text())
            ready['watch_replay'] = False
            (root/'ready.json').write_text(json.dumps(ready))
            with self.assertRaisesRegex(ValueError, 'watch-replay'):
                prepare_learner_args(args)
            ready['watch_replay'] = True
            (root/'ready.json').write_text(json.dumps(ready))
            args.buffers = root/'other-replay'
            with self.assertRaisesRegex(ValueError, 'same replay'):
                prepare_learner_args(args)

    def test_reuse_apply_at_boundaries_and_leave_reset_alone(self):
        with TemporaryDirectory() as tmp:
            args = self.fixture(Path(tmp))
            models = LearnerModels(args)
            policy = Mock(metadata={'model': {'kind': 'sac'}},
                          info={'kind': 'sac', 'step': 100, 'version': 'abc', 'learner_step': 50})
            client = Mock(last_step=100)
            client.fetch.return_value = True
            with patch('luoshi_env.policies.load_policy', return_value=policy) as load, \
                    patch('luoshi_env.rollout_learner.ActorClient', return_value=client):
                models.acquire(args, {'camera': 'wrist'})
                models.acquire(args, {'camera': 'wrist'})
                load.assert_called_once()
                self.assertEqual(client.apply_pending.call_count, 2)
                args.purpose, args.policy, args.checkpoint = 'reset', 'hold', None
                models.acquire(args, {'camera': 'wrist'})
                self.assertEqual(client.apply_pending.call_count, 2)
                args.purpose, args.policy, args.checkpoint = 'task', 'checkpoint', Path(tmp)/'bootstrap'
                client.fetch.return_value = False
                with self.assertRaisesRegex(RuntimeError, 'unavailable'):
                    models.acquire(args, {'camera': 'wrist'})
                self.assertEqual(client.apply_pending.call_count, 2)

    def test_only_completed_task_commits_are_sent(self):
        with TemporaryDirectory() as tmp:
            args = self.fixture(Path(tmp))
            args.output.mkdir()
            recorder = LearnerRecorder(args)
            recorder.models.client = Mock()
            recorder.models.client.flush.return_value = {'status': 'sent'}
            with patch('luoshi_env.session_models.ReusableRecorder.__call__', return_value=0):
                for outcome in ('success', 'failure', 'aborted'):
                    (args.output/'report.json').write_text(json.dumps(dict(
                        status='passed', export_committed=True, outcome=outcome)))
                    recorder(args, {})
                self.assertEqual(recorder.models.client.enqueue.call_count, 2)
                args.purpose = 'reset'
                recorder(args, {})
                self.assertEqual(recorder.models.client.enqueue.call_count, 2)
            recorder.close()
            recorder.models.client.close.assert_called_once()

    def test_shell_selects_online_sampling_without_old_checkpoint(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'scripts').mkdir()
            (root/'configs/local').mkdir(parents=True)
            script = Path(__file__).resolve().parents[1]/'scripts/rollout_luoshi_v5_bc.sh'
            shutil.copy(script, root/'scripts'/script.name)
            (root/'configs/local/luoshi-v5-session.env').write_text(
                'LUOSHI_DATA_ROOT="$PWD/data"\nLUOSHI_SESSION_CONFIG="$PWD/config.json"\n'
                'LUOSHI_REPLAY_DIR="$PWD/replay"\n')
            (root/'scripts/luoshi_python.sh').write_text("printf 'ARG:%s\\n' \"$@\"\n")
            env = dict(os.environ)
            env.pop('LUOSHI_LEARNER_OUTPUT', None)
            env['LUOSHI_BC_CHECKPOINT'] = str(root/'missing-old-model')
            result = subprocess.run(['bash', str(root/'scripts'/script.name),
                                     '--learner-output', str(root/'learner')],
                                    env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('ARG:stochastic', result.stdout)
            self.assertIn('ARG:--learner-output', result.stdout)


if __name__ == '__main__':
    unittest.main()
