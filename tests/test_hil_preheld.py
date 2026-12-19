"""Offline correctness tests; no HID, cameras, network or robot is opened."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from usb_insertion.hil_backend import SyntheticBackend
from usb_insertion.hil_contract import load_config
from usb_insertion.hil_controls import InjectedKeys, Takeover
from usb_insertion.hil_data import buffer_routes, episode_transitions, export_dataset
from usb_insertion.hil_env import OperatorExit, PreheldHILEnv
from usb_insertion.mouse import MouseSample

ROOT = Path(__file__).resolve().parents[1]


class TakeoverTests(unittest.TestCase):
    def sample(self, *, held=False, stop=False, motion=0., stamp=100):
        return MouseSample(np.ones(6)*motion, (int(stop), int(held)), stamp, stamp)

    def test_takeover_latches_after_mouse_release_until_explicit_handback(self):
        controller = Takeover()
        controller.select(np.ones(6), self.sample(), [], 101)
        action, source, _ = controller.select(np.ones(6)*.4, self.sample(), ['p'], 101)
        self.assertEqual(source, 'policy')
        self.assertAlmostEqual(action[0], .4)
        _, source, _ = controller.select(np.ones(6), self.sample(held=True, motion=.3), [], 101)
        self.assertEqual(source, 'human')
        action, source, _ = controller.select(np.ones(6), self.sample(), [], 101)
        self.assertEqual(source, 'human')
        self.assertFalse(action.any())
        _, source, _ = controller.select(np.ones(6), self.sample(), ['p'], 101)
        self.assertEqual(source, 'policy')

    def test_release_neutral_required_and_human_request_wins(self):
        controller = Takeover()
        controller.select(np.ones(6), self.sample(), [], 101)
        _, source, info = controller.select(np.ones(6), self.sample(motion=.5), ['p'], 101)
        self.assertEqual(source, 'human')
        self.assertTrue(info['handback_rejected'])
        _, source, _ = controller.select(np.ones(6), self.sample(), ['p', 't'], 101)
        self.assertEqual(source, 'human')
        action, source, _ = controller.select(np.ones(6), self.sample(held=True, motion=.5), [' '], 101)
        self.assertFalse(action.any())
        self.assertEqual(source, 'human')

    def test_stop_and_stale_inputs_cannot_resume_policy(self):
        controller = Takeover()
        with self.assertRaisesRegex(RuntimeError, 'stop_button'):
            controller.select(np.zeros(6), self.sample(stop=True), [], 101)
        controller.select(np.zeros(6), self.sample(), [], 101)
        with self.assertRaisesRegex(RuntimeError, 'stale_motion'):
            controller.select(np.zeros(6), self.sample(held=True, motion=.5), [], 200_000_000)

    def test_collection_never_hands_back_to_policy(self):
        controller = Takeover(collection=True)
        _, source, _ = controller.select(np.ones(6), self.sample(), ['p'], 101)
        self.assertEqual(source, 'human')


class EpisodeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.config = load_config(ROOT/'configs/hil_preheld/synthetic.json')
        self.config['output_dir'] = self.temp.name

    def tearDown(self):
        self.temp.cleanup()

    def episode(self, outcome='y', mode='collect'):
        keys = InjectedKeys()
        backend = SyntheticBackend(self.config)
        env = PreheldHILEnv(self.config, mode=mode, keys=keys, backend=backend)
        keys.push('s')
        obs, _ = env.reset()
        if mode!='collect':
            keys.push('p')
        env.step(np.ones(6)*.1)
        backend.buttons = (0, 1)
        backend.mouse_action = np.array([.2, 0, 0, 0, 0, 0])
        env.step(np.ones(6)*.7)
        backend.buttons = (0, 0)
        backend.mouse_action[:] = 0
        keys.push(outcome)
        result = env.step(np.ones(6)*.9)
        path = env.last_episode
        env.close()
        return path, result

    def test_actual_action_human_label_and_complete_next_observation(self):
        path, result = self.episode()
        self.assertEqual(result[1:4], (1., True, False))
        session, final, rows = episode_transitions(path, allow_synthetic=True)
        self.assertEqual(len(rows), 3)
        self.assertAlmostEqual(rows[1]['actions'][0], .2)
        self.assertEqual([r['rewards'] for r in rows], [0., 0., 1.])
        self.assertEqual([r['masks'] for r in rows], [1., 1., 0.])
        self.assertTrue(rows[-1]['dones'])
        self.assertFalse(rows[-1]['actions'].any())  # y must not send another policy/mouse increment.
        self.assertEqual(final['outcome'], 'success')
        self.assertEqual(set(rows[0]['observations']), {'state','wrist_1','wrist_2','side_policy'})
        with self.assertRaisesRegex(ValueError, 'Synthetic'):
            episode_transitions(path)

    def test_failure_keeps_online_and_human_corrections_but_no_positive_reward(self):
        path, _ = self.episode('f', 'online')
        _, _, rows = episode_transitions(path, allow_synthetic=True)
        self.assertEqual([r['infos']['action_source'] for r in rows], ['policy','human','human'])
        self.assertFalse(any(r['rewards'] for r in rows))
        routed = [buffer_routes(r) for r in rows]
        self.assertEqual(len(routed), 3)
        self.assertEqual(sum(demo is not None for _,demo in routed), 2)
        self.assertTrue(routed[1][1]['dones'])
        self.assertEqual(routed[1][1]['masks'], 1.)

    def test_abort_retains_committed_diagnostics_and_cannot_be_demo(self):
        keys = InjectedKeys()
        env = PreheldHILEnv(self.config, keys=keys)
        keys.push('s')
        env.reset()
        env.step(np.zeros(6))
        keys.push('q')
        with self.assertRaises(OperatorExit):
            env.step(np.zeros(6))
        env.close()
        final = json.loads((env.last_episode/'episode.json').read_text())
        self.assertEqual(final['outcome'], 'aborted')
        self.assertEqual(final['steps'], 1)
        with self.assertRaises(ValueError):
            episode_transitions(env.last_episode, allow_synthetic=True)

    def test_splits_are_episode_disjoint_and_failure_excluded(self):
        paths = [self.episode()[0] for _ in range(4)]
        paths.append(self.episode('f')[0])
        manifest = export_dataset(paths, Path(self.temp.name)/'dataset', validation_episodes=1,
                                  test_episodes=1, allow_synthetic=True)
        splits = manifest['bc_exports']
        self.assertEqual(len(splits['train']['episodes']), 2)
        ids = [e['episode_id'] for split in splits.values() for e in split['episodes']]
        self.assertEqual(len(set(ids)), 4)
        self.assertEqual(manifest['skipped'][0]['reason'], 'failure')

    def test_gripper_only_outside_episode(self):
        backend = SyntheticBackend(self.config)
        backend.gripper('open')
        self.assertEqual(backend.width, .08)
        backend.start(Path(self.temp.name))
        with self.assertRaises(RuntimeError):
            backend.gripper('close')
        backend.stop()
        backend.gripper('close')
        self.assertEqual(backend.width, .04)

    def test_timeout_stops_backend_before_requesting_human_label(self):
        config = dict(self.config, max_episode_seconds=1)
        backend = SyntheticBackend(config)
        class TimeoutKeys:
            def poll(inner):
                if not env.running:
                    return ['s']
                if env.steps >= 20:
                    self.assertFalse(backend.active)
                    return ['f']
                return []
            def close(inner):
                pass
        env = PreheldHILEnv(config, keys=TimeoutKeys(), backend=backend)
        try:
            env.reset()
            for _ in range(20):
                _, reward, done, truncated, info = env.step(np.zeros(6))
            self.assertTrue(done)
            self.assertFalse(truncated)
            self.assertEqual(reward, 0.)
            _, final, rows = episode_transitions(env.last_episode, allow_synthetic=True)
            self.assertEqual(final['outcome'], 'failure')
            self.assertEqual(rows[-1]['masks'], 0.)
        finally:
            env.close()

    def test_export_rejects_mixed_task_contracts(self):
        first = self.episode()[0]
        self.config['task'] = 'unplug'
        self.config['task_version'] = 'unplug-v1'
        second = self.episode()[0]
        with self.assertRaisesRegex(ValueError, 'Mixed tasks'):
            export_dataset([first, second], Path(self.temp.name)/'mixed',
                           validation_episodes=1, test_episodes=1, allow_synthetic=True)

    def test_tampered_command_and_missing_terminal_are_rejected(self):
        path, _ = self.episode()
        target = path/'step-000002.npz'
        with np.load(target, allow_pickle=False) as file:
            values = {k: file[k].copy() for k in file.files}
        meta = json.loads(str(values['metadata_json']))
        meta['terminal'] = False
        values['metadata_json'] = np.asarray(json.dumps(meta))
        np.savez(target, **values)
        with self.assertRaisesRegex(ValueError, 'terminal boundary'):
            episode_transitions(path, allow_synthetic=True)
        meta['terminal'] = True
        meta['command']['accepted_sequence'] += 1
        values['metadata_json'] = np.asarray(json.dumps(meta))
        np.savez(target, **values)
        with self.assertRaisesRegex(ValueError, 'unacknowledged'):
            episode_transitions(path, allow_synthetic=True)

    def test_live_template_cannot_accidentally_arm_and_spec_has_no_side_effects(self):
        with self.assertRaises(ValueError):
            load_config(ROOT/'configs/hil_preheld/fr3.example.json', live=True)
        env = PreheldHILEnv(spec_only=True)
        self.assertEqual(env.action_space.shape, (6,))
        self.assertIsNone(env.backend)
        with self.assertRaises(RuntimeError):
            env.reset()
        env.close()


if __name__=='__main__':
    unittest.main()
