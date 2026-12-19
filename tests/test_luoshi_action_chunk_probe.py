"""Offline command-stream checks; never instantiate an actual robot."""

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from luoshi_env import motion as probe


class Clock:
    value = 100.

    def __call__(self):
        return self.value


class Command:
    def __init__(self):
        self.finished = False

    def setFinished(self):
        self.finished = True


class ChunkTests(unittest.TestCase):
    def setUp(self):
        self.actions, self.phases, self.endpoints = probe.build_plan()
        self.clock = Clock()
        self.command = Command()
        self.home = np.eye(4)
        self.home[:3, 3] = [.3, .1, .4]
        self.world_to_base = np.array([[1., 0, 0], [0, 0, 1.], [0, -1., 0]])
        self.player = probe.ChunkPlayer(self.home, self.world_to_base, self.command,
                                        len(self.actions), self.clock)

    def publish(self):
        index = int(self.player.tick * probe.DT / probe.ACTION_DT)
        needed = min((len(self.actions) + 9) // 10, index // 10 + 2)
        while self.player.last_sequence + 1 < needed:
            n = self.player.last_sequence + 1
            self.player.submit(n, self.actions[n * 10:(n + 1) * 10], self.clock())

    def test_plan_four_5cm_legs_fixed_orientation(self):
        self.assertEqual(self.actions.shape, (501, 6))
        previous = np.zeros(3)
        for endpoint in self.endpoints:
            goal = np.array(endpoint['offset_world_m'])
            self.assertAlmostEqual(np.linalg.norm(goal - previous), .05)
            previous = goal
        np.testing.assert_array_equal(self.actions[-1], 0.)
        np.testing.assert_array_equal(self.actions[:, 3:], 0.)
        self.assertLess(np.max(np.linalg.norm(np.diff(self.actions[:, :3], axis=0), axis=1)) / .05, .02)

    def test_full_chunk_stream_mapping_and_roundtrip(self):
        self.publish()
        first = self.player.callback()
        np.testing.assert_array_equal(np.array(first.pos).reshape(4, 4), self.home)
        at_endpoints = {e['end_index'] * 50: e for e in self.endpoints}
        while self.player.running:
            self.clock.value += .001
            self.player.heartbeat = self.player.feedback_time = self.clock()
            self.publish()
            self.player.callback()
            if self.player.tick in at_endpoints:
                expected = self.home.copy()
                expected[:3, 3] += self.world_to_base @ at_endpoints[self.player.tick]['offset_world_m']
                np.testing.assert_allclose(self.player.target, expected, atol=1e-12)
        self.assertIsNone(self.player.error)
        self.assertTrue(self.player.completed)
        self.assertTrue(self.command.finished)
        self.assertEqual(self.player.tick, 25000)
        self.assertEqual(self.player.last_sequence, 50)
        np.testing.assert_allclose(self.player.target, self.home, atol=1e-12)

    def test_duplicate_stale_nonfinite_and_rotation_rejected(self):
        a = self.actions[:10]
        for created in (self.clock() - 1, self.clock() + .01, float('nan')):
            with self.assertRaises(ValueError):
                self.player.submit(0, a, created)
        for bad in (a + np.nan, np.ones((10, 6)), a[:, :3]):
            with self.assertRaises(ValueError):
                self.player.submit(0, bad, self.clock())
        self.player.submit(0, a, self.clock())
        with self.assertRaises(ValueError):
            self.player.submit(0, a, self.clock())

    def test_chunk_boundary_jump_rejected(self):
        self.player.submit(0, self.actions[:10], self.clock())
        bad = np.zeros((10, 6))
        bad[:, 1] = .05
        with self.assertRaisesRegex(ValueError, 'boundary'):
            self.player.submit(1, bad, self.clock())

    def test_missing_next_chunk_stops_without_extrapolation(self):
        self.player.submit(0, self.actions[:10], self.clock())
        self.player.callback()
        self.player.tick = 449
        self.clock.value += .001
        self.player.callback()
        self.assertIn('underrun', self.player.error)
        self.assertTrue(self.command.finished)

    def test_callback_gap_does_not_jump_target(self):
        self.publish()
        self.player.callback()
        self.clock.value += .021
        self.player.callback()
        self.assertIn('gap', self.player.error)
        self.assertEqual(self.player.tick, 0)

    def test_feedback_loss_stops_even_with_live_producer(self):
        self.publish()
        self.player.callback()
        self.clock.value += .151
        self.player.heartbeat = self.clock()
        self.player.callback()
        self.assertIn('watchdog', self.player.error)
        self.assertFalse(self.player.completed)

    def test_first_point_must_be_actual_pose(self):
        bad = self.actions[:10].copy()
        bad[:, 0] = .001
        with self.assertRaisesRegex(ValueError, 'initial'):
            self.player.submit(0, bad, self.clock())

    def test_invalid_transform_rejected(self):
        bad = self.home.copy()
        bad[0, 0] = -1
        with self.assertRaises(ValueError):
            probe.matrix(bad)

    def test_recording_hook_failure_stops_control_and_preserves_evidence(self):
        player = probe.ChunkPlayer(self.home, self.world_to_base, Command(), len(self.actions))
        rt = Mock()
        rt.startLoop.side_effect = lambda blocking: player.callback()
        def feedback(*args, **kwargs):
            return dict(received_monotonic=probe.time.monotonic(), drained_frames=1,
                        q=[0.]*7, dq=[0.]*7, tcp=self.home.ravel().tolist())
        robot = SimpleNamespace(prepare=lambda count: feedback(), player=player, rt=rt,
            robot=object(), sdk=SimpleNamespace(RtControllerMode=SimpleNamespace(cartesianPosition=1)),
            active=False, early_stop_errors=[])
        chunks = []
        with tempfile.TemporaryDirectory() as directory, patch.object(probe, 'receive', side_effect=feedback):
            with self.assertRaisesRegex(RuntimeError, 'recorder failed'):
                probe.execute(robot, self.actions, self.phases, self.endpoints, Path(directory),
                    on_chunk=chunks.append, on_feedback=Mock(side_effect=RuntimeError('recorder failed')))
            self.assertEqual(len(chunks), 2)
            self.assertEqual(rt.stopMove.call_count, 1)
            self.assertEqual(rt.stopLoop.call_count, 1)
            self.assertFalse(player.running)
            self.assertFalse(robot.active)
            self.assertTrue((Path(directory)/'feedback.json').exists())
            self.assertTrue((Path(directory)/'chunks.json').exists())


if __name__ == '__main__':
    unittest.main()
