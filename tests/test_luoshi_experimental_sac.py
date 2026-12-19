import json
from pathlib import Path
import tempfile
import unittest

from luoshi_env.episodes import file_hash
from luoshi_env.insertion_task import load_manifest
from luoshi_env.reward_inference import load_acceptance


class ExperimentalSacTests(unittest.TestCase):
    def test_offline_opt_in_preserves_failed_acceptance_and_hash_checks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cp = root / 'checkpoint'
            cp.mkdir()
            (cp / 'state.msgpack').write_bytes(b'fixture')
            (cp / 'metadata.json').write_text('{}')
            dataset = root / 'dataset.json'
            dataset.write_text('{}')
            acceptance = root / 'acceptance.json'
            acceptance.write_text(json.dumps(dict(
                schema='luoshi-visual-reward-acceptance-v1', status='not_ready',
                task='insertion_only', comparison='>', threshold=.85,
                checkpoint=str(cp), checkpoint_sha256=file_hash(cp/'state.msgpack'),
                metadata_sha256=file_hash(cp/'metadata.json'), dataset_path=str(dataset),
                dataset_sha256=file_hash(dataset), contract_sha256='contract')))
            before = acceptance.read_bytes()
            with self.assertRaises(ValueError):
                load_acceptance(acceptance)
            self.assertEqual(load_acceptance(acceptance, allow_unvalidated=True)['status'], 'not_ready')
            (root/'commits').mkdir()
            (root/'commits/e.json').write_text('{}')
            document = dict(schema='luoshi-insertion-prefix-v1', task='insertion_only',
                experimental_offline=True, classifier_sha256=file_hash(cp/'state.msgpack'),
                contract_sha256='contract', reward_acceptance=dict(path=str(acceptance), sha256=file_hash(acceptance)),
                episodes={'e': dict(eligible=True, commit_sha256=file_hash(root/'commits/e.json'),
                                    reward_source='experimental_visual_insertion')})
            manifest = root/'prefixes.json'
            manifest.write_text(json.dumps(document))
            with self.assertRaises(ValueError):
                load_manifest(manifest, root)
            self.assertTrue(load_manifest(manifest, root, allow_unvalidated=True)['experimental_offline'])
            self.assertEqual(before, acceptance.read_bytes())
            (cp/'state.msgpack').write_bytes(b'changed')
            with self.assertRaises(ValueError):
                load_manifest(manifest, root, allow_unvalidated=True)

    def test_experimental_policy_cannot_be_loaded_for_recording(self):
        from luoshi_env.policies import CheckpointPolicy
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory)/'metadata.json').write_text(json.dumps(dict(experimental_offline=True)))
            with self.assertRaisesRegex(ValueError, 'offline'):
                CheckpointPolicy(directory, {})

    def test_supervised_opt_in_preserves_metadata_and_contract_checks(self):
        from luoshi_env.episodes import digest
        from luoshi_env.policies import load_policy
        task = dict(images={'wrist_left': {}}, action_shape=[6])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'metadata.json'
            metadata = dict(experimental_offline=True, deployable=False,
                task_objective='insertion_only', contract=task, contract_sha256=digest(task),
                model=dict(kind='sac'), state_sha256='fixture', step=2000)
            path.write_text(json.dumps(metadata))
            before = path.read_bytes()
            policy = load_policy('checkpoint', directory, task, allow_experimental=True)
            self.assertTrue(policy.info['supervised_trial'])
            self.assertFalse(policy.info['deployable'])
            self.assertEqual(policy.info['task_objective'], 'insertion_only')
            self.assertEqual(policy.sampling, 'deterministic')
            self.assertEqual(before, path.read_bytes())
            with self.assertRaisesRegex(ValueError, 'contract differ'):
                load_policy('checkpoint', directory, dict(task, action_shape=[12]), allow_experimental=True)

    def test_diagnostic_metadata_needs_opt_in_and_complete_digest(self):
        from luoshi_env.episodes import digest
        from luoshi_env.policies import load_policy
        task = dict(images={'wrist_left': {}}, action_shape=[6])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'metadata.json'
            metadata = dict(diagnostic_only=True, deployable=False, contract=task,
                            model=dict(kind='sac'), state_sha256='fixture', step=50000)
            path.write_text(json.dumps(metadata))
            with self.assertRaisesRegex(ValueError, 'allow-experimental-policy'):
                load_policy('checkpoint', directory, task)
            with self.assertRaisesRegex(ValueError, 'missing contract_sha256'):
                load_policy('checkpoint', directory, task, allow_experimental=True)
            metadata['contract_sha256'] = 'wrong'
            path.write_text(json.dumps(metadata))
            with self.assertRaisesRegex(ValueError, 'does not match'):
                load_policy('checkpoint', directory, task, allow_experimental=True)
            metadata['contract_sha256'] = digest(task)
            path.write_text(json.dumps(metadata))
            policy = load_policy('checkpoint', directory, task, allow_experimental=True)
            self.assertTrue(policy.info['supervised_trial'])


if __name__ == '__main__':
    unittest.main()
