"""Launcher identity, dataset isolation and dual-action validation; no hardware."""

import argparse
import copy
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from unittest.mock import Mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('luoshi_cli', ROOT / 'scripts/luoshi_hil.py')
cli = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cli)


class LauncherTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.config = cli.load_config(ROOT / 'configs/luoshi_dual_hil/synthetic.json')
        self.config['output_dir'] = str(self.root / 'episodes')
        self.dataset = self.root / 'dataset'
        self.dataset.mkdir()
        exports = {}
        for split in ('train', 'validation', 'test'):
            path = self.dataset / (split + '.pkl')
            # dataset_check deliberately verifies provenance before pickle decoding.
            path.write_bytes(('unique-' + split).encode())
            exports[split] = dict(file=path.name, sha256=cli.file_digest(path), transitions=2,
                                  episodes=[dict(episode_id=split + '-episode')])
        self.manifest = dict(status='passed', schema=cli.SCHEMA, synthetic=True,
                             contract=cli.contract(self.config),
                             contract_sha256=cli.digest(cli.contract(self.config)), bc_exports=exports)
        self.save_manifest()

    def tearDown(self):
        self.temporary.cleanup()

    def save_manifest(self):
        (self.dataset / 'manifest.json').write_text(json.dumps(self.manifest))

    def test_dataset_contract_hash_backend_and_split_separation(self):
        self.assertEqual(cli.dataset_check(self.dataset, self.config), self.manifest)
        broken = copy.deepcopy(self.manifest)
        self.manifest['bc_exports']['test']['episodes'] = self.manifest['bc_exports']['train']['episodes']
        self.save_manifest()
        with self.assertRaisesRegex(ValueError, 'overlapping'):
            cli.dataset_check(self.dataset, self.config)
        self.manifest = broken
        self.manifest['synthetic'] = False
        self.save_manifest()
        with self.assertRaisesRegex(ValueError, 'contract'):
            cli.dataset_check(self.dataset, self.config)

    def test_dataset_mutation_or_noncanonical_file_rejected(self):
        (self.dataset / 'train.pkl').write_bytes(b'corrupted')
        with self.assertRaisesRegex(ValueError, 'hash changed'):
            cli.dataset_check(self.dataset, self.config)
        self.manifest['bc_exports']['train']['file'] = '../train.pkl'
        self.save_manifest()
        with self.assertRaisesRegex(ValueError, 'filename'):
            cli.dataset_check(self.dataset, self.config)

    def test_run_identity_rejects_task_model_change_and_unclaimed_checkpoints(self):
        run = self.root / 'rl'
        cli.run_contract(run, self.config, self.manifest)
        cli.run_contract(run, self.config, self.manifest)
        changed = copy.deepcopy(self.config)
        changed['task_version'] = 'other-task'
        with self.assertRaisesRegex(ValueError, 'different'):
            cli.run_contract(run, changed, self.manifest)
        with self.assertRaisesRegex(ValueError, 'different'):
            cli.run_contract(run, self.config, self.manifest, kind='bc')
        unclaimed = self.root / 'old-run'
        unclaimed.mkdir()
        (unclaimed / 'checkpoint_0').write_bytes(b'old')
        with self.assertRaisesRegex(ValueError, 'no verified identity'):
            cli.run_contract(unclaimed, self.config, self.manifest)

    def test_sac_checkpoint_requires_exact_step_and_compatible_contract(self):
        run = self.root / 'rl'
        cli.run_contract(run, self.config, self.manifest)
        (run / 'checkpoint_2').mkdir()
        (run / 'checkpoint_2/state').write_bytes(b'state')
        with self.assertRaisesRegex(ValueError, 'checkpoint-step'):
            cli.verify_checkpoint(run, None, self.config, self.manifest)
        with self.assertRaises(FileNotFoundError):
            cli.verify_checkpoint(run, 3, self.config, self.manifest)
        kind, metadata, checksum = cli.verify_checkpoint(run, 2, self.config, self.manifest)
        self.assertEqual(kind, 'sac')
        self.assertIsNone(metadata)
        self.assertEqual(len(checksum), 64)
        changed = copy.deepcopy(self.config)
        changed['training']['discount'] = .8
        with self.assertRaisesRegex(ValueError, 'contract differs'):
            cli.verify_checkpoint(run, 2, changed, self.manifest)

    def test_duplicate_role_is_rejected_while_actor_and_learner_can_coexist(self):
        with cli.acquire_run_role(self.root, 'actor') as actor:
            self.assertTrue(os.get_inheritable(actor.fileno()))
            with self.assertRaisesRegex(RuntimeError, 'Another actor'):
                cli.acquire_run_role(self.root, 'actor')
            with cli.acquire_run_role(self.root, 'learner'):
                pass
        with cli.acquire_run_role(self.root, 'actor'):
            pass

    def test_collect_explicit_execute_authorizes_only_the_operation(self):
        config = dict(self.config, backend='ar5')
        args = argparse.Namespace(command='collect', execute=True, scripted=False,
                                  successes=0, episodes=1)
        env = Mock()
        env.action_space.shape = (12,)
        env.reset.side_effect = lambda: self.assertEqual(os.environ.get('LUOSHI_HIL_EXECUTE'), '1')
        env.step.return_value = (None, 1, True, False, {})
        env.close.side_effect = lambda: self.assertEqual(os.environ.get('LUOSHI_HIL_EXECUTE'), '1')
        with patch.dict(os.environ, {}, clear=True), patch.object(cli, 'runtime_config', return_value=config), \
                patch.object(cli, 'DualHILEnv', return_value=env):
            cli.collect(args)
            self.assertNotIn('LUOSHI_HIL_EXECUTE', os.environ)
            args.execute = False
            with self.assertRaisesRegex(ValueError, '--execute'):
                cli.collect(args)
        self.assertEqual(env.reset.call_count, 1)

    def test_main_discards_inherited_motion_authorization(self):
        with patch.dict(os.environ, {'LUOSHI_HIL_EXECUTE': '1', 'LUOSHI_HIL_SCRIPTED': '1'}), \
                patch.object(sys, 'argv', ['luoshi_hil', 'check', '--config', 'unused']), \
                patch.object(cli, 'check'):
            cli.main()
            self.assertNotIn('LUOSHI_HIL_EXECUTE', os.environ)
            self.assertNotIn('LUOSHI_HIL_SCRIPTED', os.environ)

    def test_actor_and_learner_children_preserve_external_vendor_imports(self):
        vendor = self.root / 'vendor'
        vendor.mkdir()
        (vendor / 'luoshi_vendor_probe.py').write_text('VALUE = "vendor-import-ok"\n')
        for role in ('actor', 'learner'):
            args = argparse.Namespace(command=role, config=self.root / 'unused.json', dataset=self.dataset,
                run_dir=self.root / role, steps=1, execute=False, scripted=False, learner_host='127.0.0.1',
                trainer_port=5588, broadcast_port=5589)

            def child_import(executable, command, environment):
                paths = environment['PYTHONPATH'].split(os.pathsep)
                self.assertEqual(paths[0], str(ROOT / 'examples'))
                self.assertIn(str(vendor), paths)
                result = subprocess.run([executable, '-c',
                    'from luoshi_env.contract import STATE_DIM; import luoshi_vendor_probe; '
                    'print(STATE_DIM, luoshi_vendor_probe.VALUE)'], env=environment, cwd=ROOT,
                    text=True, capture_output=True, check=True)
                self.assertEqual(result.stdout.strip(), '105 vendor-import-ok')

            with patch.dict(os.environ, {'PYTHONPATH': str(vendor)}), \
                    patch.object(cli, 'runtime_config', return_value=self.config), \
                    patch.object(cli, 'checked_config', return_value=self.config), \
                    patch.object(cli.os, 'execve', side_effect=child_import):
                cli.launch(args)

    def test_evaluation_retains_aborted_attempt_when_cleanup_fails(self):
        output = self.root / 'evaluation'
        args = argparse.Namespace(config=self.root / 'config.json', output=output, dataset=self.dataset,
                                  checkpoint=self.root / 'checkpoint', checkpoint_step=1,
                                  execute=False, scripted=False, episodes=1)
        env = Mock()
        env.reset.side_effect = RuntimeError('reset failed')
        env.close.side_effect = RuntimeError('cleanup failed')
        with patch.object(cli, 'runtime_config', return_value=self.config), \
                patch.object(cli, 'load_config', return_value=self.config), \
                patch.object(cli, 'dataset_check', return_value=self.manifest), \
                patch.object(cli, 'verify_checkpoint', return_value=('sac', None, 'hash')), \
                patch.object(cli, 'load_policy', return_value=lambda obs: np.zeros(12)), \
                patch.object(cli, 'DualHILEnv', return_value=env):
            with self.assertRaisesRegex(RuntimeError, 'cleanup failed'):
                cli.evaluate(args)
        report = json.loads((output / 'evaluation.json').read_text())
        self.assertEqual((report['attempts'], report['aborted_attempts'], report['completed']), (1, 1, 0))

    def make_bc_checkpoint(self):
        run = self.root / 'bc'
        snapshot = run / 'checkpoints/step_00000002'
        snapshot.mkdir(parents=True)
        (snapshot / 'state.msgpack').write_bytes(b'fixture')
        model = dict(kind='bc', exp_name=cli.EXPERIMENT, image_keys=list(cli.CAMERAS),
                     encoder_type='resnet-pretrained', train=dict(schema=cli.SCHEMA,
                         sha256=self.manifest['bc_exports']['train']['sha256']))
        metadata = dict(config=model, format='serl-offline-state-v1', step=2,
                        state_sha256=cli.file_digest(snapshot / 'state.msgpack'))
        (snapshot / 'metadata.json').write_text(json.dumps(metadata))
        cli.run_contract(run, self.config, self.manifest, kind='bc', completed_bc=True)
        return snapshot, metadata

    def test_bc_rejects_fr3_weights_and_corrupt_payload_before_model_restore(self):
        path, metadata = self.make_bc_checkpoint()
        self.assertEqual(cli.verify_checkpoint(path, None, self.config, self.manifest)[0], 'bc')
        metadata['config']['exp_name'] = 'hil_preheld'
        (path / 'metadata.json').write_text(json.dumps(metadata))
        with self.assertRaisesRegex(ValueError, 'dual-arm'):
            cli.verify_checkpoint(path, None, self.config, self.manifest)
        metadata['config']['exp_name'] = cli.EXPERIMENT
        (path / 'metadata.json').write_text(json.dumps(metadata))
        (path / 'state.msgpack').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'hash changed'):
            cli.verify_checkpoint(path, None, self.config, self.manifest)

    def test_live_requires_execute_and_disallows_scripted_operator(self):
        args = argparse.Namespace(config=self.root / 'not-read', execute=False, scripted=False)
        with patch.object(cli, 'checked_config', return_value={'backend': 'ar5'}):
            with self.assertRaisesRegex(ValueError, '--execute'):
                cli.runtime_config(args)
            args.scripted = True
            with self.assertRaisesRegex(ValueError, 'synthetic'):
                cli.runtime_config(args)

    def test_evaluation_cannot_write_to_collection_directory(self):
        args = argparse.Namespace(config=self.root / 'not-read', output=Path(self.config['output_dir']))
        with patch.object(cli, 'runtime_config', return_value=self.config), patch.object(cli, 'load_config', return_value=self.config):
            with self.assertRaisesRegex(ValueError, 'separate'):
                cli.evaluate(args)

    def test_spec_only_experiment_has_dual_spaces_without_device_imports(self):
        source = '''
import importlib.abc, os, sys
class Block(importlib.abc.MetaPathFinder):
 def find_spec(self, name, path=None, target=None):
  if name.split('.')[0] in ('xCoreSDK_python', 'pyrealsense2', 'pyzed', 'easyhid', 'serial', 'pymodbus'):
   raise AssertionError('Unexpected hardware dependency: ' + name)
sys.meta_path.insert(0, Block())
from experiments.mappings import CONFIG_MAPPING
config=CONFIG_MAPPING['luoshi_dual_hil']()
env=config.get_environment(fake_env=True)
assert env.action_space.shape==(12,)
assert env.observation_space['state'].shape==(1,105)
assert config.setup_mode=='dual-arm-fixed-gripper'
env.close()
'''
        environment = dict(os.environ, LUOSHI_HIL_CONFIG=str(ROOT / 'configs/luoshi_dual_hil/synthetic.json'),
                           PYTHONPATH=os.pathsep.join(str(ROOT / p) for p in ('serl_robot_infra', 'serl_launcher', 'examples')),
                           PYTHONDONTWRITEBYTECODE='1')
        subprocess.run([sys.executable, '-c', source], env=environment, cwd=ROOT,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True, timeout=30)


class ValidationMetricTests(unittest.TestCase):
    def rows(self, dimension):
        return [dict(actions=np.full(dimension, float(i), np.float32),
                     observations={'state': np.zeros((1, 3), np.float32)}) for i in (1, 2, 3)]

    def test_metrics_normalize_by_actual_dual_action_dimension(self):
        from serl_launcher.utils.offline_training import bc_validation
        class Agent:
            def sample_actions(self, observations, argmax):
                return np.zeros((len(observations['state']), 12))
        result = bc_validation(Agent(), self.rows(12), batch_size=2)
        self.assertAlmostEqual(result['normalized_action_mse'], 14 / 3)
        self.assertAlmostEqual(result['normalized_action_mae'], 2)
        self.assertEqual(len(result['per_axis_rmse']), 12)
        self.assertEqual(result['transitions'], 3)

    def test_six_axis_regression_and_prediction_broadcast_rejected(self):
        from serl_launcher.utils.offline_training import bc_validation
        class Agent:
            def __init__(self, n): self.n = n
            def sample_actions(self, observations, argmax):
                return np.zeros((len(observations['state']), self.n))
        self.assertAlmostEqual(bc_validation(Agent(6), self.rows(6), 2)['normalized_action_mse'], 14 / 3)
        with self.assertRaisesRegex(ValueError, 'shape mismatch'):
            bc_validation(Agent(1), self.rows(12), 2)
        with self.assertRaises(ValueError):
            bc_validation(Agent(12), [], 2)


if __name__ == '__main__':
    unittest.main()
