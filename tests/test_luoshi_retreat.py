"""Flange retreat geometry, finite RT dispatch and keyboard ownership; no hardware."""

import copy
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from luoshi_env.cartesian_control import VelocityPlayer, load_teleop_reference
from luoshi_env.retreat import SessionArbiter, retreat_plan
from luoshi_env.reset_orientation import orientation_plan, check_robot, checked_rotation


class RetreatTests(unittest.TestCase):
    def test_taught_rotation_is_finite_in_all_control_frames_and_keeps_position(self):
        for frame in ('world', 'base', 'tool'):
            with self.subTest(frame=frame):
                settings, _, row, player, clock = self.fixture(frame)
                home = np.array(row['tcp'])
                goal = Rotation.from_rotvec([.15, -.32, .41]).as_matrix() @ home[:3, :3]
                settings['ANGULAR_DIRECTION'] = (-1, 1, -1)
                settings['RESET_ORIENTATION_TARGET'] = dict(tcp_rotation_in_base=goal.tolist(),
                                                           flange_T_tcp=row['flange_T_tcp'])
                # Rebuild the player so it sees the asymmetric directions.
                command = SimpleNamespace(pos=home.ravel().tolist(), setFinished=lambda: None)
                player = VelocityPlayer(home, np.asarray(row['world_to_base']), command, lambda: clock.value, settings)
                player.callback()
                plan = orientation_plan(row, settings)
                self.assertLessEqual(np.max(np.abs(plan['action'])), 1.)
                previous = np.linalg.norm(Rotation.from_matrix(goal @ home[:3, :3].T).as_rotvec())
                for tick in range(1, 2501):
                    clock.value = 100. + tick*.001
                    player.heartbeat = player.feedback_time = clock.value
                    if (tick-1) % 50 == 0:
                        player.submit(dict(sequence=(tick-1)//50, epoch=1, source='human',
                            action=plan['action'], retreat=plan, input_motion_ns=0,
                            sent_monotonic_ns=round(clock.value*1e9)), home)
                    player.callback()
                    self.assertIsNone(player.error)
                    np.testing.assert_allclose(player.target[:3, 3], home[:3, 3], atol=1e-12)
                    remaining = np.linalg.norm(Rotation.from_matrix(goal @ player.target[:3, :3].T).as_rotvec())
                    self.assertLessEqual(remaining, previous + 1e-9)
                    previous = remaining
                np.testing.assert_allclose(player.target[:3, :3], goal, atol=1e-10)

    def test_orientation_rejects_task_session_and_changed_robot_tool_or_base(self):
        settings, _, row, player, clock = self.fixture()
        target = dict(tcp_rotation_in_base=np.eye(3).tolist(), flange_T_tcp=row['flange_T_tcp'],
                      robot_id_sha256='test', base_pose=[0.]*6)
        plan = orientation_plan(row, dict(settings, RESET_ORIENTATION_TARGET=target))
        with self.assertRaisesRegex(ValueError, 'independent reset'):
            player.submit(dict(sequence=0, epoch=1, source='human', action=plan['action'],
                retreat=plan, sent_monotonic_ns=round(clock.value*1e9)), row['tcp'])
        initial = dict(robot_info=dict(id_sha256='test'), flange_T_tcp=row['flange_T_tcp'], base_pose=[0.]*6)
        check_robot(target, initial)
        for key, value in [('robot_info',dict(id_sha256='other')),('flange_T_tcp',np.eye(4).tolist()),
                           ('base_pose',[.1]*6)]:
            with self.assertRaisesRegex(ValueError, 'changed'):
                check_robot(target, dict(initial, **{key:value}))
        with self.assertRaises(ValueError):
            checked_rotation(np.zeros((3,3)))

    def fixture(self, frame='world'):
        settings = dict(load_teleop_reference(), CONTROL_FRAME=frame,
                        MAX_LINEAR_SPEED_M_S=(.08, .10, .12), LINEAR_DIRECTION=(-1, 1, -1))
        flange = np.eye(4)
        flange[:3, :3] = Rotation.from_euler('xyz', [.3, -.7, .2]).as_matrix()
        flange[:3, 3] = [.3, .1, .4]
        tool = np.eye(4)
        tool[:3, :3] = Rotation.from_euler('xyz', [-.2, .4, .5]).as_matrix()
        tool[:3, 3] = [.02, .01, .15]
        home = flange @ tool
        world_to_base = Rotation.from_euler('xyz', [.6, -.1, .3]).as_matrix()
        row = dict(tcp=home.tolist(), target_tcp=home.tolist(), flange_T_tcp=tool.tolist(),
                   world_to_base=world_to_base.tolist())
        clock = SimpleNamespace(value=100.)
        command = SimpleNamespace(pos=home.ravel().tolist(), setFinished=lambda: None)
        player = VelocityPlayer(home, world_to_base, command, lambda: clock.value, settings)
        player.callback()
        return settings, flange, row, player, clock

    def mouse(self, now, moving=False):
        return dict(axes=[.5 if moving else 0.] + [0.]*5, motion_ns=now)

    def test_tilted_flange_rotated_tcp_and_all_control_frames_stop_at_five_cm(self):
        for frame in ('world', 'base', 'tool'):
            with self.subTest(frame=frame):
                settings, flange, row, player, clock = self.fixture(frame)
                plan = retreat_plan(row, settings)
                home = np.array(row['tcp'])
                expected = home[:3, 3] - .05 * flange[:3, 2]
                np.testing.assert_allclose(plan['goal_base'], expected, atol=1e-12)
                self.assertLessEqual(np.max(np.abs(plan['action'])), 1.)
                for tick in range(1, 1601):
                    clock.value = 100. + tick*.001
                    player.heartbeat = player.feedback_time = clock.value
                    if (tick-1) % 50 == 0:
                        player.submit(dict(sequence=(tick-1)//50, epoch=1, source='human',
                            action=plan['action'], retreat=plan, input_motion_ns=0,
                            sent_monotonic_ns=round(clock.value*1e9)), home)
                    player.callback()
                    self.assertIsNone(player.error)
                    offset = player.target[:3, 3] - home[:3, 3]
                    self.assertLessEqual(np.linalg.norm(offset), .050000000001)
                    np.testing.assert_allclose(np.cross(offset, flange[:3, 2]), 0, atol=1e-12)
                    np.testing.assert_allclose(player.target[:3, :3], home[:3, :3], atol=1e-12)
                np.testing.assert_allclose(player.target[:3, 3], expected, atol=1e-12)
                # Repeated keepalives cannot extend the finite movement.
                self.assertAlmostEqual(np.linalg.norm(player.position-home[:3, 3]), .05, places=12)

    def test_retreat_watchdog_and_full_goal_envelope_remain_enforced(self):
        settings, _, row, player, clock = self.fixture()
        plan = retreat_plan(row, settings)
        message = dict(sequence=0, epoch=1, source='human', action=plan['action'], retreat=plan,
                       sent_monotonic_ns=round(clock.value*1e9))
        player.settings = dict(settings, MAX_TRANSLATION_M=.025)
        with self.assertRaisesRegex(ValueError, 'envelope'):
            player.submit(message, row['tcp'])
        player.settings = settings
        bad = copy.deepcopy(message)
        bad['retreat']['goal_base'][0] += .01
        with self.assertRaisesRegex(ValueError, 'goal/action'):
            player.submit(bad, row['tcp'])
        player.submit(message, row['tcp'])
        clock.value += settings['INPUT_TIMEOUT'] + .01
        player.last_tick = clock.value - .001
        player.heartbeat = player.feedback_time = clock.value
        player.callback()
        self.assertIn('producer timed out', player.error)

    def test_multiarm_takeover_repeat_suppression_completion_and_resume(self):
        settings, _, row, _, _ = self.fixture()
        arbiter = SessionArbiter('online', {a: dict(settings=settings) for a in ('left', 'right')})
        robots = {a: copy.deepcopy(row) for a in ('left', 'right')}
        now = 100_000_000_000
        def select(keys, moving=False):
            return arbiter.select(self.mouse(now, moving), keys, now, robots)
        select(['2'])
        select(['p'])
        action, meta = select(['r'])
        self.assertEqual((meta['source'], meta['takeover_id'], meta['selected_arm']), ('human', 1, 'right'))
        np.testing.assert_array_equal(action[:6], 0)
        self.assertTrue(np.any(action[6:]))
        epoch, goal = meta['epoch'], meta['retreat']['goal_base']
        for _ in range(30):
            now += 50_000_000
            _, repeated = select(['r'])
            self.assertEqual(repeated['epoch'], epoch)
            self.assertEqual(repeated['retreat']['goal_base'], goal)
        robots['right']['target_tcp'] = np.array(row['tcp'])
        robots['right']['target_tcp'][:3, 3] = goal
        action, meta = select([])
        np.testing.assert_array_equal(action, 0)
        self.assertNotIn('retreat', meta)
        action, _ = select([], moving=True)
        np.testing.assert_array_equal(action, 0)
        action, _ = select(['t'], moving=True)
        self.assertTrue(np.any(action[6:]))

    def test_space_and_t_cancel_finite_movement_with_new_epoch(self):
        for mode in ('demo', 'online'):
            for key in (' ', 't', 'p', '2'):
                with self.subTest(mode=mode, key=key):
                    settings, _, row, player, clock = self.fixture()
                    arbiter = SessionArbiter(mode, {a: dict(settings=settings) for a in ('left', 'right')})
                    now = 100_000_000_000
                    robots = dict(left=row, right=row)
                    action, meta = arbiter.select(self.mouse(now), ['r'], now, robots)
                    player.submit(dict(meta, sequence=0, action=action[:6].tolist(), sent_monotonic_ns=now), row['tcp'])
                    clock.value += .001
                    player.callback()
                    before = player.target.copy()
                    now += 50_000_000
                    action, stopped = arbiter.select(self.mouse(now), [key], now, robots)
                    self.assertNotIn('retreat', stopped)
                    self.assertGreater(stopped['epoch'], meta['epoch'])
                    clock.value = now/1e9
                    player.submit(dict(stopped, sequence=1, action=action[:6].tolist(), sent_monotonic_ns=now), before)
                    clock.value = now/1e9 + .001
                    player.last_tick = clock.value - .001
                    player.callback()
                    self.assertIsNone(player.error)
                    np.testing.assert_allclose(player.target, before, atol=1e-12)

    def test_non_neutral_mouse_and_simultaneous_space_do_not_start_retreat(self):
        settings, _, row, _, _ = self.fixture()
        for keys, moving in ((['r'], True), (['r', ' '], False)):
            arbiter = SessionArbiter('demo', dict(left=dict(settings=settings)))
            _, meta = arbiter.select(self.mouse(100_000_000_000, moving), keys, 100_000_000_000, dict(left=row))
            self.assertNotIn('retreat', meta)

    def test_synthetic_recording_exports_retreat_receipts_and_holds_at_goal(self):
        from luoshi_env.episodes import episode_rows
        from luoshi_env.session import record
        from luoshi_env.session_config import ROOT, load

        def operator(step, mode, ending):
            return {2: ['r'], 80: ['y']}.get(step, []), dict(axes=[0.]*6, motion_ns=time.monotonic_ns())

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = SimpleNamespace(backend='synthetic', mode='demo', policy='none', checkpoint=None,
                buffers=root/'replay', output=root/'episode-run', scripted=True, mouse_path=None,
                seconds=15, ending='success', sdk_root=ROOT/'unused-sdk')
            config = load(ROOT/'configs/luoshi_session/insertion.example.json')
            with patch('luoshi_env.session.fixture', operator):
                self.assertEqual(record(args, config), 0)
            report = json.loads((args.output/'report.json').read_text())
            self.assertEqual(report['outcome'], 'success')
            self.assertEqual(report['buffer_counts']['demo_buffer'], 80)
            _, _, rows = episode_rows(args.output/'episode')
            self.assertEqual(len(rows), 80)
            commands = json.loads((args.output/'robots/left/submitted.json').read_text())
            moves = [c for c in commands if c.get('retreat')]
            self.assertTrue(moves)
            goal = moves[0]['retreat']['goal_base']
            self.assertTrue(all(c['retreat']['goal_base'] == goal for c in moves))
            self.assertNotIn('retreat', commands[-1])
            np.testing.assert_array_equal(commands[-1]['action'], 0)
            feedback = json.loads((args.output/'robots/left/feedback.json').read_text())
            np.testing.assert_allclose(np.array(feedback[-1]['tcp']).reshape(4, 4)[:3, 3], goal, atol=1e-12)


if __name__ == '__main__':
    unittest.main()
