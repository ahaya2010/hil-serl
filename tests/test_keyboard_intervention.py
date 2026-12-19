"""Safety and provenance properties of keyboard intervention, no global input."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from nubelax_sim.intervention import KeyboardIntervention


class KeyboardTests(unittest.TestCase):
    def control(self):
        controls = KeyboardIntervention()
        controls.key('SPACE', True)
        return controls

    def test_no_input_or_shift_alone_is_not_correction(self):
        controls = self.control()
        self.assertIsNone(controls.sample())
        controls.key('LEFT_SHIFT', True)
        self.assertIsNone(controls.sample())
        controls.key('W', True)
        np.testing.assert_array_equal(controls.sample(), np.array([.2, 0, 0, 0, 0, 0], np.float32))
        self.assertEqual(controls.segment_id, 1)

    def test_release_restores_policy_and_repeat_does_not_toggle(self):
        controls = self.control()
        controls.key('LEFT_SHIFT', True)
        controls.key('F', True)
        self.assertIsNotNone(controls.sample())
        controls.key('LEFT_SHIFT', False)
        self.assertIsNone(controls.sample())
        controls.key('SPACE', True, repeat=True)
        self.assertFalse(controls.paused)
        controls.key('F', False)
        controls.key('LEFT_SHIFT', True)
        self.assertIsNone(controls.sample())

    def test_focus_loss_clears_and_does_not_auto_resume(self):
        controls = self.control()
        controls.key('LEFT_SHIFT', True)
        controls.key('W', True)
        controls.sample()
        controls.focus(False)
        self.assertTrue(controls.paused)
        self.assertEqual(controls.keys, set())
        controls.key('W', True)
        controls.focus(True)
        self.assertIsNone(controls.sample())
        self.assertTrue(controls.paused)
        controls.key('SPACE', True)
        self.assertIsNone(controls.sample())

    def test_reset_only_paused_and_exit_clears(self):
        controls = self.control()
        controls.key('BACKSPACE', True)
        self.assertFalse(controls.reset_requested)
        controls.key('SPACE', True)
        controls.key('BACKSPACE', True)
        self.assertTrue(controls.reset_requested)
        controls.key('ESCAPE', True)
        self.assertTrue(controls.quit and controls.paused)
        self.assertIsNone(controls.sample())

    def test_opposing_keys_do_not_create_empty_segments(self):
        controls = self.control()
        controls.key('LEFT_SHIFT', True)
        controls.key('W', True)
        controls.key('S', True)
        self.assertIsNone(controls.sample())
        self.assertEqual(controls.segment_id, 0)

    def test_twenty_segments_have_action_event_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'events.jsonl'
            controls = KeyboardIntervention(path, synthetic=True)
            controls.key('SPACE', True)
            for _ in range(20):
                controls.key('LEFT_SHIFT', True)
                controls.key('R', True)
                self.assertIsNotNone(controls.sample())
                controls.key('R', False)
                self.assertIsNone(controls.sample())
                controls.key('LEFT_SHIFT', False)
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual(sum(r['event']=='segment_start' for r in rows), 20)
            self.assertEqual(sum(r['event']=='segment_end' for r in rows), 20)
            self.assertTrue(all(r['synthetic'] for r in rows))
            self.assertEqual([r['event_id'] for r in rows], list(range(1, len(rows)+1)))


if __name__ == '__main__':
    unittest.main()
