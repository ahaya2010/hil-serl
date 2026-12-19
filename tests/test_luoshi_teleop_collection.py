"""Pure teleoperation selection, numbering and durable online-format recording."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from luoshi_env.session import record, fixture
from luoshi_env.session_config import load
from luoshi_env.teleop_collection import collect, select_arm, next_episode_index

ROOT = Path(__file__).resolve().parents[1]


def config_with_both_arms():
    config = load(ROOT/'configs/luoshi_session/insertion-v5.example.json')
    config['arms']['right'] = dict(host_env='LUOSHI_ARM_RIGHT_HOST', local_env='LUOSHI_LOCAL_HOST',
        gripper=None, payload_reference=dict(path='xcore/example/dual_arm_drag_payload.py', prefix='RIGHT'))
    config['arm_order'].append('right')
    config['force_telemetry']['arms']['right'] = dict(host_env='LUOSHI_ARM_RIGHT_HOST', local_env='LUOSHI_LOCAL_HOST')
    return config


def arguments(root):
    return SimpleNamespace(config=root/'config.json', data_root=root, backend='synthetic',
        scripted=True, ending='success', max_episodes=2, seconds=10, reset_seconds=10,
        mouse_path=None, sdk_root=ROOT/'unused-sdk', preview_camera=None, preview_port=39206,
        checkpoint=None, reward_acceptance=None, persistent_capture=False, upload_success=False,
        reset_kind='fixed', reset_speed_scale=.2)


class TeleopCollectionTests(unittest.TestCase):
    def test_cli_selects_arm_preview_port_and_allows_override(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root/'config.json'
            config.write_text(json.dumps(config_with_both_arms()))
            for arm, extra, port in [('left', [], 39206), ('right', [], 39208),
                                     ('right', ['--preview-port', '39300'], 39300)]:
                with self.subTest(arm=arm, extra=extra):
                    result = subprocess.run([sys.executable, str(ROOT/'scripts/luoshi_collect_teleop.py'),
                        '--config', str(config), '--data-root', str(root), '--arm', arm,
                        '--check', *extra], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn(f'http://127.0.0.1:{port}', result.stdout)

    def test_arm_selection_preserves_camera_and_uses_own_payload_and_force(self):
        config = config_with_both_arms()
        before = deepcopy(config)
        right = select_arm(config, 'right')
        self.assertEqual(right['arm_order'], ['right'])
        self.assertEqual(right['arms']['right']['payload_reference']['prefix'], 'RIGHT')
        self.assertEqual(list(right['force_telemetry']['arms']), ['right'])
        self.assertEqual(right['cameras'], config['cameras'])
        self.assertEqual(config, before)
        with self.assertRaises(ValueError):
            select_arm(select_arm(config, 'left'), 'right')
        config['force_telemetry']['enabled'] = False
        with self.assertRaises(ValueError):
            select_arm(config, 'right')

    def test_numbering_survives_restart_and_reset_has_no_training_buffer(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = arguments(root)
            args.scripted = False
            choices = iter(['s'])
            calls = []
            def recorder(trial, config):
                calls.append(trial)
                trial.output.mkdir(parents=True)
                reset = trial.purpose == 'reset'
                session = dict(collection_episode_index=trial.collection_episode_index) if not reset else {}
                (trial.output/'session.json').write_text(json.dumps(session))
                result = dict(status='passed', outcome='success', steps=4, export_committed=not reset,
                    termination_key=None if reset else 'y', termination_reason='fixed_pose_reset_complete' if reset else 'operator_success',
                    children={'robot:right': dict(cleanup_confirmed=True)})
                (trial.output/'report.json').write_text(json.dumps(result))
                return 0
            config = select_arm(config_with_both_arms(), 'right')
            self.assertEqual(collect(args, config, recorder=recorder, between=lambda: next(choices)), 0)
            self.assertEqual([call.purpose for call in calls], ['task', 'reset', 'task'])
            self.assertIsNone(calls[1].buffers)
            self.assertTrue(calls[1].auto_retreat)
            self.assertEqual(calls[1].reset_speed_scale, .2)
            self.assertTrue(calls[2].auto_start)
            self.assertEqual([call.collection_episode_index for call in calls if call.purpose == 'task'], [1, 2])
            self.assertEqual(next_episode_index(root/'right'), 3)
            args.max_episodes = 1
            self.assertEqual(collect(args, config, recorder=recorder), 0)
            self.assertEqual(calls[-1].collection_episode_index, 3)
            self.assertEqual(next_episode_index(root/'left'), 1)

    def test_uncommitted_episode_stops_before_another_trial(self):
        with tempfile.TemporaryDirectory() as directory:
            args = arguments(Path(directory))
            def recorder(trial, config):
                trial.output.mkdir(parents=True)
                (trial.output/'report.json').write_text(json.dumps(dict(status='passed', outcome='success',
                    steps=4, export_committed=False, children={'robot:right': dict(cleanup_confirmed=True)})))
                return 0
            with self.assertRaisesRegex(RuntimeError, 'not committed'):
                collect(args, select_arm(config_with_both_arms(), 'right'), recorder=recorder)

    def test_right_arm_end_to_end_has_online_schema_force_and_human_actions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = arguments(root)
            args.max_episodes = 1
            config = select_arm(config_with_both_arms(), 'right')
            def operator(step, mode, ending):
                keys, mouse = fixture(step, mode, ending)
                if step in (10, 20):
                    keys += ['p', 'r']
                return keys, mouse
            with patch('luoshi_env.session.fixture', operator):
                self.assertEqual(collect(args, config, recorder=record), 0)
            run = next((root/'right').glob('online-*'))
            session = json.loads((run/'episode/session.json').read_text())
            self.assertEqual(session['schema'], 'luoshi-hil-v2')
            self.assertEqual(session['mode'], 'online')
            self.assertEqual(session['contract']['arm_order'], ['right'])
            self.assertEqual(session['collection_episode_index'], 1)
            self.assertEqual(session['batch_episode_index'], 1)
            self.assertTrue(session['teleop_only'])
            self.assertFalse((run/'robots/left').exists())
            self.assertTrue((run/'force_telemetry/right/samples.json').exists())
            for path in (run/'episode').glob('step-*.npz'):
                with np.load(path, allow_pickle=False) as step:
                    self.assertEqual(step['obs_state'].shape, (1, 23))
                    self.assertEqual(step['action'].shape, (6,))
                    metadata = json.loads(step['metadata_json'].item())
                    self.assertEqual(metadata['command']['source'], 'human')
                    self.assertEqual(metadata['command']['selected_arm'], 'right')
                    self.assertEqual(list(metadata['force_telemetry']['observation']['arms']), ['right'])
            self.assertEqual(len(list((root/'right/replay/commits').glob('*.json'))), 1)

    def test_reset_speed_scales_all_three_stages_without_changing_goal(self):
        from luoshi_env.cartesian_control import load_teleop_reference
        from luoshi_env.fixed_pose_reset import translation_plan, fixed_orientation_plan
        from luoshi_env.retreat import retreat_plan
        from scipy.spatial.transform import Rotation
        robot = dict(tcp=np.eye(4).tolist(), flange_T_tcp=np.eye(4).tolist(), world_to_base=np.eye(3).tolist())
        goal = np.eye(4)
        goal[0, 3] = .03
        goal[:3, :3] = Rotation.from_euler('z', .2).as_matrix()
        settings = load_teleop_reference()
        settings['MANUAL_RESET_TARGET'] = dict(tcp_in_base=goal.tolist(), flange_T_tcp=np.eye(4).tolist())
        for plan in (retreat_plan, translation_plan, fixed_orientation_plan):
            normal = plan(robot, settings)
            slow = plan(robot, dict(settings, RESET_SPEED_SCALE=.2))
            np.testing.assert_allclose(slow['action'], np.asarray(normal['action'])*.2)
            np.testing.assert_allclose(slow['goal_base'], normal['goal_base'])

    def test_pending_disk_does_not_block_reset_and_close_finishes_durability(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = arguments(root)
            args.persistent_capture = True
            calls = []
            class PendingRecorder:
                def __call__(self, trial, config):
                    calls.append(trial)
                    trial.output.mkdir(parents=True)
                    reset = trial.purpose == 'reset'
                    if reset:
                        first = json.loads((calls[0].output/'report.json').read_text())
                        self.assert_pending = not first['export_committed']
                    if not reset:
                        (trial.output/'session.json').write_text(json.dumps(dict(collection_episode_index=trial.collection_episode_index)))
                    result = dict(status='passed', outcome='success', steps=4, export_committed=False,
                        termination_key='y' if not reset else None,
                        termination_reason='fixed_pose_reset_complete' if reset else 'operator_success',
                        persistent_capture=True, persistence_queued=True, held_stationary=True,
                        children={'robot:right':dict(held_stationary=True)})
                    (trial.output/'report.json').write_text(json.dumps(result))
                    return 0
                def close(self):
                    for trial in calls:
                        path=trial.output/'report.json'
                        result=json.loads(path.read_text())
                        result.update(export_committed=trial.purpose=='task', persistence_status='durable')
                        path.write_text(json.dumps(result))
            recorder = PendingRecorder()
            with patch('luoshi_env.session_models.ReusableRecorder', return_value=recorder):
                self.assertEqual(collect(args, select_arm(config_with_both_arms(), 'right')), 0)
            self.assertTrue(recorder.assert_pending)
            summary=json.loads(next((root/'right/collections').glob('batch-*/report.json')).read_text())
            self.assertTrue(all(item['export_committed'] for item in summary['episodes']))

    def test_real_persistent_right_collection_resets_and_flushes_on_exit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = arguments(root)
            args.persistent_capture = True
            args.reset_kind = 'withdraw-then-fixed'
            args.reset_seconds = 20
            pose = np.eye(4)
            pose[:3, 3] = [.4, 0., .3]
            target = root/'right-target.json'
            target.write_text(json.dumps(dict(schema='luoshi-reset-pose-v1', arm='right',
                tcp_in_base=pose.tolist(), flange_T_tcp=np.eye(4).tolist())))
            config = select_arm(config_with_both_arms(), 'right')
            config['arms']['right']['manual_reset_pose_path'] = str(target)
            config['success_reset'] = dict(kind='withdraw_then_fixed', withdraw_distance_m=.04)
            self.assertEqual(collect(args, config), 0)
            episodes = sorted((root/'right').glob('online-*'))
            self.assertEqual(len(episodes), 2)
            for run in episodes:
                result = json.loads((run/'report.json').read_text())
                self.assertEqual(result['persistence_status'], 'durable')
                self.assertTrue(result['export_committed'])
            reset = next((root/'right/resets').glob('reset-*'))
            result = json.loads((reset/'report.json').read_text())
            self.assertEqual(result['termination_reason'], 'fixed_pose_reset_complete')
            withdrawal = result['automatic_retreat_plan']
            start = np.asarray(withdrawal['start_tcp'])[:3, 3]
            np.testing.assert_allclose(np.asarray(withdrawal['goal_base'])-start, [0., 0., -.04], atol=1e-8)
            self.assertLessEqual(np.max(np.abs(withdrawal['action'])), .2)
            self.assertIsNotNone(result['automatic_fixed_translation_plan'])
            self.assertIsNotNone(result['automatic_orientation_plan'])
            self.assertFalse(result['export_committed'])
            self.assertEqual(len(list((root/'right/replay/commits').glob('*.json'))), 2)


if __name__ == '__main__':
    unittest.main()
