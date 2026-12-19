"""Dual-arm contract, takeover, journaling and interrupted replay acceptance."""

import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import numpy as np

from luoshi_env.contract import ARMS, CAMERAS, contract, digest, load_config, pack_state, spaces, validate_config
from luoshi_env.controls import InjectedKeys, Takeover, map_axes
from luoshi_env.data import episode_transitions, export_dataset
from luoshi_env.env import DualHILEnv, OperatorExit
from luoshi_env.replay import audit_buffers, commit_buffers, read_committed
from luoshi_env.synthetic import SyntheticBackend
from usb_insertion.mouse import MouseSample

ROOT = Path(__file__).resolve().parents[1]


class ContractAndControlTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config(ROOT/'configs/luoshi_dual_hil/synthetic.json')

    def samples(self, *, left=0., right=0., pressed=False, stop=False, stamp=100):
        return {arm: MouseSample(np.array([value, 0, 0, 0, 0, 0]),
            (int(stop), int(pressed)), stamp, stamp) for arm, value in zip(ARMS, (left, right))}

    def test_state_has_both_measured_and_reference_poses_and_relative_pose(self):
        backend = SyntheticBackend(self.config)
        state = pack_state(backend.states, backend.grippers, self.config['world_T_base'])
        self.assertEqual(state.shape, (1, 105))
        np.testing.assert_allclose(state[0, 96:99], [0, .8, 0], atol=1e-6)
        backend.states['right']['reference_pose'][0, 3] += .001
        changed = pack_state(backend.states, backend.grippers, self.config['world_T_base'])
        self.assertNotEqual(state[0, 71], changed[0, 71])
        backend.grippers['left']['position_valid'] = False
        with self.assertRaisesRegex(ValueError, 'Measured gripper'):
            pack_state(backend.states, backend.grippers, self.config['world_T_base'])

    def test_config_refuses_legacy_schema_bad_axes_and_live_unreviewed(self):
        for modify in [lambda c: c.update(schema='fr3-preheld-v1'),
                       lambda c: c['teleop']['mapping']['left'].update(axes=[0]*6),
                       lambda c: c.update(gripper_mode='learned')]:
            c = copy.deepcopy(self.config)
            modify(c)
            with self.assertRaises(ValueError):
                validate_config(c)
        with self.assertRaises(ValueError):
            validate_config(self.config, live=True)

    def test_contract_tracks_mapping_scale_and_calibration_not_output_path(self):
        c = copy.deepcopy(self.config)
        c['output_dir'] = '/tmp/another-output'
        self.assertEqual(digest(contract(c)), digest(contract(self.config)))
        c['driver']['action_scale'][0] *= 2
        self.assertNotEqual(digest(contract(c)), digest(contract(self.config)))

    def test_calibrated_rotation_and_axis_modes(self):
        mapping = copy.deepcopy(self.config['teleop']['mapping']['left'])
        mapping.update(gain=[1]*6, base_R_input=[[0,-1,0],[1,0,0],[0,0,1]])
        np.testing.assert_allclose(map_axes([1,0,0,1,0,0], mapping), [0,1,0,0,1,0])
        np.testing.assert_allclose(map_axes([1,0,0,1,0,0], mapping, 'rotation'), [0,0,0,0,1,0])

    def test_twenty_latched_takeovers_cancel_whole_pair_until_explicit_handback(self):
        control = Takeover(self.config['teleop'])
        policy = np.ones(12)*.4
        for _ in range(20):
            _, source, info = control.select(policy, self.samples(), ['p'], 101)
            self.assertEqual(source, 'policy')
            action, source, info = control.select(policy, self.samples(left=.5, pressed=True), [], 101)
            self.assertEqual(source, 'human')
            self.assertTrue(action[0] > 0)
            self.assertFalse(action[6:].any())
            self.assertEqual(info['arm_sources'], {'left':'human','right':'hold'})
            action, source, _ = control.select(policy, self.samples(), [], 101)
            self.assertEqual(source, 'human')
            self.assertFalse(action.any())
        self.assertEqual(info['takeover_id'], 20)

    def test_two_mice_and_simultaneous_takeover_wins_handback(self):
        config = copy.deepcopy(self.config['teleop'])
        config['mouse_count'] = 2
        control = Takeover(config)
        control.select(np.zeros(12), self.samples(), [], 101)
        action, source, info = control.select(np.ones(12), self.samples(left=.3, right=-.4, pressed=True), ['p'], 101)
        self.assertEqual(source, 'human')
        self.assertGreater(action[0], 0)
        self.assertLess(action[6], 0)
        self.assertEqual(set(info['arm_sources'].values()), {'human'})

    def test_switch_requires_neutral_and_forces_pair_hold(self):
        control = Takeover(self.config['teleop'])
        control.select(np.zeros(12), self.samples(), ['p'], 101)
        _, _, info = control.select(np.ones(12), self.samples(left=.5), ['2'], 101)
        self.assertTrue(info['handback_rejected'])
        self.assertEqual(control.active_arm, 'left')
        action, source, info = control.select(np.ones(12), self.samples(), ['2', 'p'], 101)
        self.assertFalse(action.any())
        self.assertEqual((source, control.active_arm), ('human', 'right'))

    def test_stop_stale_nan_reject_before_policy(self):
        control = Takeover(self.config['teleop'])
        with self.assertRaises(RuntimeError):
            control.select(np.ones(12), self.samples(stop=True), ['p'], 101)
        control.select(np.ones(12), self.samples(), [], 101)
        with self.assertRaises(RuntimeError):
            control.select(np.ones(12), self.samples(left=.5, pressed=True), [], 200_000_000)
        with self.assertRaises(ValueError):
            control.select(np.full(12, np.nan), self.samples(), [], 101)


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.config = load_config(ROOT/'configs/luoshi_dual_hil/synthetic.json')
        self.config['output_dir'] = str(self.root/'episodes')
        self.output = redirect_stdout(io.StringIO())
        self.output.__enter__()

    def tearDown(self):
        self.output.__exit__(None, None, None)
        self.temp.cleanup()

    def episode(self, mode='online', outcome='y'):
        keys = InjectedKeys()
        backend = SyntheticBackend(self.config)
        env = DualHILEnv(self.config, keys=keys, backend=backend, mode=mode)
        try:
            keys.push('s')
            env.reset()
            keys.push('p')
            env.step(np.ones(12)*.2)
            keys.push('t')
            env.step(np.ones(12)*.7)
            keys.push(outcome)
            env.step(np.ones(12))
            return env.last_episode
        finally:
            env.close()

    def rows(self):
        _, _, rows = episode_transitions(self.episode(), allow_synthetic=True)
        for row in rows:
            row['infos'].pop('intervene_action', None)
        return rows

    def pending(self, rows, end=2):
        return dict(step=end, online=rows,
            demo=[dict(copy.deepcopy(r), dones=True) for r in rows if r['infos']['action_source']=='human'])

    def test_complete_episode_sources_action_terminal_and_schema(self):
        path = self.episode()
        session, final, rows = episode_transitions(path, allow_synthetic=True)
        self.assertEqual(session['schema'], 'luoshi-dual-hil-v1')
        self.assertEqual([r['infos']['action_source'] for r in rows], ['policy','human','human'])
        self.assertEqual([r['rewards'] for r in rows], [0,0,1])
        self.assertFalse(rows[-1]['actions'].any())
        self.assertEqual(rows[-1]['masks'], 0)
        with self.assertRaisesRegex(ValueError, 'Synthetic'):
            episode_transitions(path)

    def test_export_splits_whole_episodes_and_excludes_online_failure(self):
        paths = [self.episode('collect') for _ in range(4)]
        paths += [self.episode('collect', 'f'), self.episode('online')]
        manifest = export_dataset(paths, self.root/'dataset', validation_episodes=1,
                                  test_episodes=1, allow_synthetic=True)
        ids = [e['episode_id'] for part in manifest['bc_exports'].values() for e in part['episodes']]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(len(ids), 4)
        self.assertEqual(len(manifest['skipped']), 2)

    def test_corrupt_single_arm_ack_is_rejected(self):
        path = self.episode()
        step = path/'step-000001.npz'
        with np.load(step) as record:
            arrays = {name: record[name].copy() for name in record.files}
        meta = json.loads(str(arrays['metadata_json']))
        meta['command']['arms']['right']['dispatched_monotonic_ns'] = meta['timing']['decision_monotonic_ns']+1
        arrays['metadata_json'] = np.asarray(json.dumps(meta))
        np.savez(step, **arrays)
        with self.assertRaisesRegex(ValueError, 'dual-arm dispatch'):
            episode_transitions(path, allow_synthetic=True)

    def test_aborted_episode_keeps_committed_diagnostics(self):
        keys = InjectedKeys()
        env = DualHILEnv(self.config, keys=keys)
        keys.push('s')
        env.reset()
        env.step(np.zeros(12))
        keys.push('q')
        with self.assertRaises(OperatorExit):
            env.step(np.zeros(12))
        env.close()
        final = json.loads((env.last_episode/'episode.json').read_text())
        self.assertEqual((final['outcome'], final['steps']), ('aborted', 1))
        with self.assertRaises(ValueError):
            episode_transitions(env.last_episode, allow_synthetic=True)

    def test_replay_roundtrip_and_restart_no_duplicates(self):
        pending = self.pending(self.rows())
        commit_buffers(self.root/'rl', pending)
        self.assertEqual(pending['online'], [])
        result = audit_buffers(self.root/'rl')
        self.assertEqual((result['online_transitions'],result['correction_transitions']), (3,2))
        rows = read_committed(self.root/'rl','buffer')
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            commit_buffers(self.root/'rl', self.pending(rows,5))
        self.assertEqual(len(read_committed(self.root/'rl','buffer')), 3)

    def test_power_loss_before_marker_restores_neither_half_then_retry_once(self):
        pending = self.pending(self.rows())
        with patch('luoshi_env.replay.atomic_json', side_effect=OSError('disk failure')):
            with self.assertRaises(OSError):
                commit_buffers(self.root/'rl', pending)
        self.assertEqual(len(pending['online']), 3)
        self.assertEqual(read_committed(self.root/'rl','buffer'), [])
        self.assertEqual(len(audit_buffers(self.root/'rl')['ignored_uncommitted_files']), 2)
        commit_buffers(self.root/'rl', pending)
        self.assertEqual(len(read_committed(self.root/'rl','demo_buffer')), 2)

    def test_committed_corruption_refuses_resume(self):
        commit_buffers(self.root/'rl', self.pending(self.rows()))
        path = next((self.root/'rl/demo_buffer').glob('*.pkl'))
        path.write_bytes(b'corrupt')
        with self.assertRaisesRegex(ValueError, 'corrupt'):
            audit_buffers(self.root/'rl')

    def test_interrupted_manifest_temporary_does_not_block_next_commit(self):
        directory = self.root / 'rl' / 'buffer_commits'
        directory.mkdir(parents=True)
        leftover = directory / 'commit_000000000002.json.tmp'
        leftover.write_bytes(b'{partial writer killed before rename')
        commit_buffers(self.root / 'rl', self.pending(self.rows()))
        self.assertTrue(leftover.exists())  # Retain diagnostics, never restore it.
        self.assertEqual(audit_buffers(self.root / 'rl')['online_transitions'], 3)

    def test_spec_only_refuses_devices_and_fixed_gripper_refuses_episode_commands(self):
        env = DualHILEnv(self.config, spec_only=True)
        with self.assertRaisesRegex(RuntimeError, 'Spec-only'):
            env.reset()
        backend = SyntheticBackend(self.config)
        backend.start()
        with self.assertRaises(RuntimeError):
            backend.gripper('open')

    def test_bad_live_action_echo_aborts_before_returning_training_transition(self):
        class CorruptReceipt(SyntheticBackend):
            def command(self, action, **kwargs):
                receipt = super().command(action, **kwargs)
                receipt['action'][0] = .99
                return receipt
        keys = InjectedKeys()
        backend = CorruptReceipt(self.config)
        env = DualHILEnv(self.config, keys=keys, backend=backend)
        keys.push('s')
        env.reset()
        with self.assertRaisesRegex(ValueError, 'provenance'):
            env.step(np.zeros(12))
        self.assertFalse(backend.active)
        final = json.loads((env.last_episode/'episode.json').read_text())
        self.assertEqual((final['steps'], final['outcome']), (0, 'aborted'))
        env.close()

    def test_pre_action_next_state_is_not_a_valid_training_step(self):
        class OldFeedback(SyntheticBackend):
            last_command = None
            def command(self, action, **kwargs):
                receipt = super().command(action, **kwargs)
                self.last_command = receipt
                return receipt
            def observe(self):
                obs, meta, raw = super().observe()
                if self.last_command:
                    meta['timing']['arms']['right']['host_received_monotonic_ns'] = (
                        self.last_command['arms']['right']['dispatched_monotonic_ns']-1)
                return obs, meta, raw
        keys = InjectedKeys()
        env = DualHILEnv(self.config, keys=keys, backend=OldFeedback(self.config))
        keys.push('s')
        env.reset()
        with self.assertRaisesRegex(ValueError, 'pre-action'):
            env.step(np.zeros(12))
        env.close()

    def test_invalid_correction_cannot_publish_a_commit(self):
        pending = self.pending(self.rows())
        pending['demo'][0]['actions'][0] += .1
        with self.assertRaisesRegex(ValueError, 'Correction differs'):
            commit_buffers(self.root/'rl', pending)
        self.assertEqual(audit_buffers(self.root/'rl')['commits'], 0)
        self.assertEqual(len(pending['online']), 3)


if __name__ == '__main__':
    unittest.main()
