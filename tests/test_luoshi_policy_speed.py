"""Policy slowdown reaches robot receipts and replay without changing human control."""

import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from luoshi_env.policy_execution import execution_action, validate_scale
from luoshi_env.policies import HoldPolicy
from luoshi_env.session_config import ROOT, load, deployment, contract


class ConstantPolicy(HoldPolicy):
    def propose(self, obs):
        return np.array([.5, -.4, .3, -.2, .1, -.6], np.float32)


class PolicySpeedTests(unittest.TestCase):
    def test_invalid_scale_or_proposal_cannot_be_hidden_by_slowdown(self):
        for scale in (0, -1, 1.01, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                validate_scale(scale)
        with self.assertRaises(ValueError):
            execution_action([2.] * 6, .2)

    def test_record_verify_and_replay_use_executed_action(self):
        from luoshi_env.episodes import episode_rows
        from luoshi_env.session import record
        from luoshi_env.verification import verify
        from luoshi_env.cartesian_control import axes_action, load_teleop_reference

        def operator(step, mode, ending):
            keys = {0: ['p'], 2: ['t'], 4: ['p'], 6: ['y']}.get(step, [])
            axes = [.2] * 6 if 2 <= step < 4 else [0.] * 6
            return keys, dict(axes=axes, motion_ns=time.monotonic_ns())

        config = load(ROOT / 'configs/luoshi_session/insertion.example.json')
        arms, cameras = deployment(config, 'synthetic')
        policy = ConstantPolicy(contract(config, 'synthetic', arms, cameras), 'bc')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = SimpleNamespace(backend='synthetic', mode='online', policy='checkpoint',
                checkpoint=None, buffers=root/'replay', output=root/'run', scripted=True,
                mouse_path=None, seconds=15, ending='success', sdk_root=ROOT/'unused-sdk',
                policy_speed_scale=.2)
            with patch('luoshi_env.session.fixture', operator):
                self.assertEqual(record(args, config, policy=policy), 0)
            session, final, rows = episode_rows(args.output/'episode')
            self.assertEqual(session['policy_speed_scale'], .2)
            self.assertEqual(final['outcome'], 'success')
            commands = json.loads((args.output/'robots/left/submitted.json').read_text())
            human = axes_action([.2]*6, load_teleop_reference()['DEADZONE'])
            self.assertEqual(len(rows), 6)
            for index, (row, command) in enumerate(zip(rows, commands)):
                expected = human if 2 <= index < 4 else execution_action(policy.propose({}), .2)
                np.testing.assert_allclose(command['action'], expected)
                np.testing.assert_allclose(row['actions'], expected, rtol=1e-6)
            self.assertEqual(verify(args.output, args.buffers, root/'verify', True, video=False), 0)


if __name__ == '__main__':
    unittest.main()
