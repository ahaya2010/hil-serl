"""Terminal arrows and recorded teleop scaling, without hardware access."""

import json
import os
from pathlib import Path
import pty
import tempfile
import termios
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from luoshi_env.cartesian_control import axes_action, load_teleop_reference
from luoshi_env.retreat import SessionArbiter, retreat_plan
from usb_insertion.hil_controls import TerminalKeys


class TerminalArrowTests(unittest.TestCase):
    def setUp(self):
        self.master, slave = pty.openpty()
        self.stdin = os.fdopen(slave, 'r')
        self.addCleanup(os.close, self.master)
        self.addCleanup(self.stdin.close)
        self.saved = termios.tcgetattr(slave)
        with patch('sys.stdin', self.stdin):
            self.keys = TerminalKeys()
        self.addCleanup(self.keys.close)

    def poll(self, data):
        os.write(self.master, data)
        return self.keys.poll()

    def test_arrows_and_letters_in_one_read_and_terminal_restoration(self):
        self.assertEqual(self.poll(b'S\x1b[B\x1b[A\x1bOB\x1bOA q'),
                         ['s', 'down', 'up', 'down', 'up', ' ', 'q'])
        self.assertEqual(self.keys.poll(), [])
        self.keys.close()
        self.assertEqual(termios.tcgetattr(self.stdin.fileno()), self.saved)

    def test_split_sequences_remain_pending_across_polls(self):
        for data in (b'\x1b', b'['):
            self.assertEqual(self.poll(data), [])
        self.assertEqual(self.poll(b'B'), ['down'])
        self.assertEqual(self.poll(b'\x1bO'), [])
        self.assertEqual(self.poll(b'A'), ['up'])

    def test_other_special_keys_never_leak_arm_digits_or_letters(self):
        self.assertEqual(self.poll(b'\x1b[3~\x1b[12~\x1b[C\x1bOD'), [])
        self.assertEqual(self.poll(b'\x1b[1;2A\x1b[1;2BTF'), ['up', 'down', 't', 'f'])


class TeleopScaleTests(unittest.TestCase):
    def setUp(self):
        self.settings = load_teleop_reference()
        self.arms = {a: dict(settings=self.settings) for a in ('left', 'right')}
        self.now = 100_000_000_000
        self.mouse = dict(axes=[.3, -.4, .5, -.6, .7, -.8], motion_ns=self.now)
        self.neutral = dict(axes=[0.]*6, motion_ns=self.now)
        self.robots = {a: dict(tcp=np.eye(4).tolist(), target_tcp=np.eye(4).tolist(),
                              flange_T_tcp=np.eye(4).tolist(), world_to_base=np.eye(3).tolist())
                       for a in self.arms}
        self.arbiter = SessionArbiter('demo', self.arms)

    def select(self, keys, mouse=None):
        return self.arbiter.select(self.mouse if mouse is None else mouse, keys, self.now, self.robots)

    def test_default_six_axes_scaling_reversal_bounds_and_persistence(self):
        baseline, original = self.select([])
        np.testing.assert_array_equal(baseline[:6], axes_action(self.mouse['axes'], self.settings['DEADZONE']))
        for keys, scale in ((['down'], .7), (['down'], .49), ([], .49),
                            (['up'], .7), (['up'], 1.), (['up'], 1.),
                            (['down']*100, .01), (['up']*100, 1.)):
            action, meta = self.select(keys)
            np.testing.assert_allclose(action, baseline * scale)
            self.assertAlmostEqual(meta['teleop_scale'], scale)
            self.assertEqual(meta['epoch'], original['epoch'])
        self.assertEqual(SessionArbiter('demo', self.arms).teleop_scale, 1.)

    def test_hold_resume_and_arm_switch_preserve_scale(self):
        baseline, _ = self.select([])
        action, _ = self.select(['down', ' '])
        np.testing.assert_array_equal(action, 0)
        action, _ = self.select(['up'])
        np.testing.assert_array_equal(action, 0)
        self.select(['2', 'down'], self.neutral)
        action, meta = self.select(['t'])
        np.testing.assert_array_equal(action[:6], 0)
        np.testing.assert_allclose(action[6:], baseline[:6]*.7)
        self.assertEqual(meta['selected_arm'], 'right')

    def test_small_scale_does_not_bypass_deadzone_handback_or_stale_input(self):
        self.arbiter = SessionArbiter('online', self.arms)
        self.select(['down']*100)
        _, meta = self.select(['p'])
        self.assertTrue(meta['handback_rejected'])
        stale = dict(self.mouse, motion_ns=self.now-300_000_000)
        action, meta = self.select(['down'], stale)
        np.testing.assert_array_equal(action, 0)
        self.assertTrue(meta['input_recovery_hold'])
        near_center = dict(self.neutral, axes=[self.settings['DEADZONE']/2]*6)
        action, _ = self.select(['t'], near_center)
        np.testing.assert_array_equal(action, 0)

    def test_policy_ownership_and_retreat_are_unaffected(self):
        self.arbiter = SessionArbiter('online', self.arms)
        _, meta = self.select(['p', 'down'], self.neutral)
        self.assertEqual(meta['source'], 'policy')
        _, meta = self.select(['down'], self.neutral)
        self.assertEqual(meta['source'], 'policy')
        plan = retreat_plan(self.robots['left'], self.settings)
        for keys in (['r', 'down'], ['down'], ['up']):
            action, meta = self.select(keys, self.neutral)
            np.testing.assert_allclose(action[:6], plan['action'])
            np.testing.assert_array_equal(action[6:], 0)
            self.assertEqual(meta['retreat']['goal_base'], plan['goal_base'])

    def test_synthetic_recording_receipts_and_replay_use_scaled_actions(self):
        from luoshi_env.episodes import episode_rows
        from luoshi_env.session import record
        from luoshi_env.session_config import ROOT, load

        def operator(step, mode, ending):
            keys = {1: ['down'], 2: ['down'], 3: ['up'], 4: ['up'], 6: ['y']}.get(step, [])
            return keys, dict(axes=[.2]*6, motion_ns=time.monotonic_ns())

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = SimpleNamespace(backend='synthetic', mode='demo', policy='none', checkpoint=None,
                buffers=root/'replay', output=root/'run', scripted=True, mouse_path=None,
                seconds=15, ending='success', sdk_root=ROOT/'unused-sdk')
            config = load(ROOT/'configs/luoshi_session/insertion.example.json')
            with patch('luoshi_env.session.fixture', operator):
                self.assertEqual(record(args, config), 0)
            _, final, rows = episode_rows(args.output/'episode')
            self.assertEqual(final['outcome'], 'success')
            commands = json.loads((args.output/'robots/left/submitted.json').read_text())
            self.assertEqual(len(rows), 6)
            baseline = axes_action([.2]*6, self.settings['DEADZONE'])
            for row, command, scale in zip(rows, commands, [1., .7, .49, .7, 1., 1.]):
                self.assertAlmostEqual(command['teleop_scale'], scale)
                np.testing.assert_allclose(command['action'], baseline*scale)
                np.testing.assert_allclose(row['actions'], baseline*scale, rtol=1e-6)


if __name__ == '__main__':
    unittest.main()
