"""No hardware: episode-gated learner scheduling, including restart boundaries."""
import json
import unittest

from luoshi_env.learner_pacing import EpisodeUpdateGate


class LearnerPacingTests(unittest.TestCase):
    def finish_block(self, gate):
        for _ in range(50):
            self.assertFalse(gate.waiting)
            gate.updated()
        self.assertTrue(gate.waiting)

    def test_two_blocks_need_ten_unique_success_or_failure_episodes(self):
        gate = EpisodeUpdateGate()
        self.finish_block(gate)
        with self.assertRaises(RuntimeError):
            gate.updated()
        for i in range(9):
            gate.admit(str(i), 'success' if i % 2 else 'failure')
            gate.admit(str(i), 'success')
            self.assertTrue(gate.waiting)
        self.assertEqual(gate.progress()['episodes_needed'], 1)
        gate.admit('9', 'failure')
        self.assertFalse(gate.waiting)
        self.finish_block(gate)
        self.assertEqual(gate.progress()['episodes_received'], 0)
        for i in range(10):
            gate.admit(str(i), 'success')
        self.assertTrue(gate.waiting)

    def test_aborted_truncated_unknown_do_not_unlock(self):
        gate = EpisodeUpdateGate()
        self.finish_block(gate)
        for outcome in ('aborted', 'truncated', 'unlabelled', 'reset', None):
            for i in range(20):
                gate.admit(f'{outcome}-{i}', outcome)
        self.assertEqual(gate.progress()['episodes_needed'], 10)

    def test_training_arrivals_are_not_banked(self):
        gate = EpisodeUpdateGate()
        for i in range(30):
            gate.admit(str(i), 'success')
        self.finish_block(gate)
        for i in range(30):
            gate.admit(str(i), 'success')
        self.assertEqual(gate.progress()['episodes_received'], 0)

    def test_burst_does_not_unlock_multiple_blocks(self):
        gate = EpisodeUpdateGate()
        self.finish_block(gate)
        for i in range(30):
            gate.admit(str(i), 'failure')
        self.finish_block(gate)
        self.assertEqual(gate.progress()['episodes_needed'], 10)

    def test_resume_wait_keeps_partial_count_and_dedup(self):
        gate = EpisodeUpdateGate()
        self.finish_block(gate)
        for i in range(7):
            gate.admit(str(i), 'success')
        restored = EpisodeUpdateGate(state=json.loads(json.dumps(gate.snapshot())))
        for i in range(9):
            restored.admit(str(i), 'failure')
        self.assertTrue(restored.waiting)
        restored.admit('9', 'success')
        self.assertFalse(restored.waiting)

    def test_resume_mid_block_preserves_remaining_updates(self):
        gate = EpisodeUpdateGate()
        for _ in range(21):
            gate.updated()
        restored = EpisodeUpdateGate(state=gate.snapshot())
        for _ in range(29):
            restored.updated()
        self.assertTrue(restored.waiting)
        with self.assertRaises(ValueError):
            EpisodeUpdateGate(block_steps=100, state=gate.snapshot())


if __name__ == '__main__':
    unittest.main()
