"""Recording boundary, clock, intervention, splitting and atomic publication tests."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from nubelax_sim.episode_data import (EpisodeRecorder, atomic_write, load_episode,
                                     stratified_split, transitions, validate_episode)
from nubelax_sim.insertion_env import NubelaXSimEnv


class EpisodeDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = NubelaXSimEnv()

    @classmethod
    def tearDownClass(cls):
        cls.env.close()

    def record_timeout(self, path):
        obs, info = self.env.reset(seed=123)
        recorder = EpisodeRecorder(obs, info, {'source': 'unit-test'})
        proposed = np.zeros(6, np.float32)
        for step in range(200):
            if step == 0:
                self.env.set_intervention([.1, 0, 0, 0, 0, 0], source='scripted')
            obs, reward, t, tr, info = self.env.step(proposed)
            recorder.append(proposed, obs, reward, t, tr, info, 'hold')
        return recorder.finish(path)

    def test_roundtrip_timeout_keeps_zero_actions_and_intervention(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'episode.npz'
            arrays = self.record_timeout(path)
            loaded = load_episode(path)
            for key in arrays:
                np.testing.assert_array_equal(arrays[key], loaded[key])
            rows = list(transitions(loaded))
            self.assertEqual(len(rows), 200)
            self.assertTrue(rows[-1]['dones'])
            self.assertEqual(rows[-1]['masks'], 1)
            self.assertTrue(loaded['has_intervention'][0])
            np.testing.assert_array_equal(rows[0]['actions'], loaded['intervention_actions'][0])
            self.assertEqual(np.count_nonzero(loaded['policy_actions']), 0)
            self.assertEqual(np.count_nonzero(loaded['executed_actions'][1:]), 0)
            for i in range(199):
                np.testing.assert_array_equal(rows[i]['next_observations']['wrist_1'],
                                              rows[i+1]['observations']['wrist_1'])
            for field in ('action_timestamp_ns', 'camera_timestamp_ns'):
                corrupted = dict(loaded)
                corrupted[field] = loaded[field].copy()
                corrupted[field][0] += 1
                with self.assertRaises(ValueError):
                    validate_episode(corrupted)
            corrupted = dict(loaded, terminated=loaded['terminated'].copy())
            corrupted['terminated'][0] = True
            with self.assertRaises(ValueError):
                validate_episode(corrupted)

    def test_incomplete_episode_cannot_be_published(self):
        obs, info = self.env.reset(seed=12)
        recorder = EpisodeRecorder(obs, info, {})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'partial.npz'
            with self.assertRaises(ValueError):
                recorder.finish(path)
            self.assertFalse(path.exists())

    def test_controller_rejection_records_zero_duration_failure(self):
        from nubelax.policy_schema import WorkspaceViolation
        obs, info = self.env.reset(seed=12)
        recorder = EpisodeRecorder(obs, info, {})
        with patch.object(self.env.physics.controller, 'accept', side_effect=WorkspaceViolation('test')):
            obs, reward, terminated, truncated, info = self.env.step(np.zeros(6))
        recorder.append(np.zeros(6), obs, reward, terminated, truncated, info, 'rejected')
        with tempfile.TemporaryDirectory() as directory:
            arrays = recorder.finish(Path(directory) / 'rejected.npz')
            self.assertEqual(np.diff(arrays['observation_timestamp_ns'])[0], 0)
            self.assertEqual(list(transitions(arrays))[0]['masks'], 0)
            with self.assertRaises(ValueError):
                recorder.append(np.zeros(6), obs, reward, terminated, truncated, info, 'extra')

    def test_failed_atomic_write_leaves_no_partial_or_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'episode.npz'
            def fail(stream):
                stream.write(b'partial')
                raise RuntimeError('Simulated disk/write failure')
            with self.assertRaises(RuntimeError):
                atomic_write(path, fail)
            self.assertEqual(list(Path(directory).iterdir()), [])
            atomic_write(path, lambda stream: stream.write(b'original'))
            with self.assertRaises(FileExistsError):
                atomic_write(path, lambda stream: stream.write(b'replacement'))
            self.assertEqual(path.read_bytes(), b'original')

    def test_stratified_split_is_deterministic_and_disjoint(self):
        records = [{'episode_id':f'{case}-{i}', 'stratum':case}
                   for case, count in [('success',60),('a',7),('b',7),('c',7),('d',7),('e',6),('f',6)]
                   for i in range(count)]
        first = stratified_split(records, (.7,.15,.15), 42)
        self.assertEqual(first, stratified_split(records, (.7,.15,.15), 42))
        self.assertEqual([len(v) for v in first.values()], [70,15,15])
        self.assertEqual(len(set(i for group in first.values() for i in group)), 100)
        for group in first.values():
            self.assertEqual({i.split('-')[0] for i in group}, {'success','a','b','c','d','e','f'})


if __name__ == '__main__':
    unittest.main()
