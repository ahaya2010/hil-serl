"""Continuous collection boundaries and measured reset completion; no hardware."""
import copy
import json
from pathlib import Path
from queue import Queue
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from luoshi_env.capture import FrameSink
from luoshi_env.cartesian_control import load_teleop_reference
from luoshi_env.continuous_collection import AutomaticRetreat, ResetCancelled, collect, next_phase
from usb_insertion.timing import Sample


def fake_operator(channel, stop, path):
    channel.put(dict(kind='ready', source='operator'))
    while not stop.wait(.005):
        channel.put(dict(kind='operator', source='operator',
                         payload=dict(axes=[0.]*6, motion_ns=time.monotonic_ns())))
    channel.put(dict(kind='done', source='operator', error=None))


class ContinuousCollectionTests(unittest.TestCase):
    def test_rotation_starts_only_after_retreat_measured_settling_and_can_be_cancelled(self):
        from scipy.spatial.transform import Rotation
        reset, robots, mouse = self.setup_reset()
        goal_rotation = Rotation.from_euler('y', .3).as_matrix()
        reset.settings['RESET_ORIENTATION_TARGET'] = dict(tcp_rotation_in_base=goal_rotation.tolist(),
                                                         flange_T_tcp=np.eye(4).tolist())
        reset.update(mouse, [], 1_000_000_000, robots)
        self.assertEqual(reset.update(mouse, [], 1_250_000_000, robots), (['r'], False))
        robots['left']['target_tcp'][2][3] = -.05
        reset.update(mouse, [], 2_000_000_000, robots)
        self.assertIsNone(reset.orientation_plan)
        robots['left']['tcp'][2][3] = -.05
        reset.update(mouse, [], 2_100_000_000, robots)
        self.assertEqual(reset.update(mouse, [], 2_350_000_000, robots), (['r'], False))
        np.testing.assert_allclose(reset.orientation_plan['goal_base'], [0,0,-.05])
        with self.assertRaises(ResetCancelled):
            reset.update(mouse, [' '], 2_400_000_000, robots)
        for key in ('tcp','target_tcp'):
            pose=np.asarray(robots['left'][key]); pose[:3,:3]=goal_rotation
            robots['left'][key]=pose.tolist()
        self.assertFalse(reset.update(mouse, [], 3_000_000_000, robots)[1])
        self.assertTrue(reset.update(mouse, [], 3_250_000_000, robots)[1])

    def setup_reset(self):
        settings = load_teleop_reference()
        reset = AutomaticRetreat({'left': {'settings': settings}})
        row = dict(tcp=np.eye(4).tolist(), target_tcp=np.eye(4).tolist(),
                   flange_T_tcp=np.eye(4).tolist(), world_to_base=np.eye(3).tolist(), dq=[0.]*7)
        return reset, {'left': row}, dict(axes=[0.]*6, motion_ns=0)

    def test_reset_once_waits_for_actual_arrival_and_settling(self):
        reset, robots, mouse = self.setup_reset()
        self.assertEqual(reset.update(mouse, [], 1_000_000_000, robots), ([], False))
        self.assertEqual(reset.update(mouse, [], 1_250_000_000, robots), (['r'], False))
        goal = reset.plan['goal_base']
        robots['left']['target_tcp'][2][3] = goal[2]
        # Commanded arrival alone must not start the next episode.
        self.assertFalse(reset.update(mouse, [], 2_000_000_000, robots)[1])
        robots['left']['tcp'][2][3] = goal[2]
        self.assertFalse(reset.update(mouse, [], 2_100_000_000, robots)[1])
        self.assertTrue(reset.update(mouse, [], 2_350_000_000, robots)[1])
        self.assertAlmostEqual(goal[2], -.05)

    def test_moving_mouse_waits_before_reset_but_cancels_after_start(self):
        reset, robots, mouse = self.setup_reset()
        mouse['axes'][0] = .5
        self.assertEqual(reset.update(mouse, [], 1_000_000_000, robots), ([], False))
        mouse['axes'][0] = 0
        reset.update(mouse, [], 2_000_000_000, robots)
        reset.update(mouse, [], 2_250_000_000, robots)
        mouse['axes'][0] = .5
        with self.assertRaises(ResetCancelled):
            reset.update(mouse, [], 2_300_000_000, robots)
        for key in (' ', 'q', 'y', 't', 'p', 'x', 'r'):
            with self.assertRaises(ResetCancelled):
                reset.update(mouse, [key], 2_400_000_000, robots)

    def test_cutoff_keeps_queued_frames_and_rejects_later_receipts(self):
        with tempfile.TemporaryDirectory() as directory:
            cutoff = SimpleNamespace(value=0)
            channel = Queue()
            sink = FrameSink(Path(directory)/'wrist_left', 'wrist_left', channel,
                             defer_sync=True, recording_cutoff=cutoff)
            now = time.monotonic_ns()
            def sample(i):
                return Sample('wrist_left', i, now+i, float(i), 'test',
                              {'rgb': np.zeros((16, 16, 3), np.uint8)})
            sink.append(sample(1))
            cutoff.value = now+2
            sink.append(sample(2))  # Already received at cutoff, still flushed.
            sink.append(sample(3))
            sink.close()
            self.assertEqual(sink.count, 2)
            self.assertEqual(channel.qsize(), 2)
            self.assertEqual(len(list(sink.root.glob('frame-*.npz'))), 2)

    def test_failure_and_abort_pause_and_success_requires_commit_and_cleanup(self):
        report = dict(status='passed', outcome='success', export_committed=True,
                      children={'robot:left': {'cleanup_confirmed': True}})
        self.assertEqual(next_phase(report, 0), 'reset')
        for field, value in (('status', 'failed'), ('export_committed', False), ('termination_key', 'q')):
            self.assertEqual(next_phase(dict(report, **{field: value}), 0), 'stop')
        for outcome in ('failure', 'aborted', 'unlabelled'):
            self.assertEqual(next_phase(dict(report, outcome=outcome), 0), 'manual')
        report['children']['robot:left']['cleanup_confirmed'] = False
        self.assertEqual(next_phase(report, 0), 'stop')

    def run_collection(self, outcomes, reset_reason='automatic_retreat_complete'):
        calls = []
        self.resume_count = 0
        def resume():
            self.resume_count += 1
            return True
        remaining = iter(outcomes)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = SimpleNamespace(config=root/'config.json', data_root=root, buffers=root/'replay',
                                   max_episodes=len(outcomes), reset_seconds=15)
            def recorder(trial, config):
                calls.append(copy.copy(trial))
                trial.output.mkdir(parents=True)
                is_reset = trial.purpose == 'reset'
                outcome = 'unlabelled' if is_reset else next(remaining)
                report = dict(status='passed', outcome=outcome, export_committed=not is_reset,
                              termination_reason=reset_reason if is_reset else 'operator_'+outcome,
                              children={'robot:left': {'cleanup_confirmed': True}})
                (trial.output/'report.json').write_text(json.dumps(report))
                return 0
            code = collect(args, dict(task_objective='insertion_only', arm_order=['left']),
                           recorder=recorder, resume=resume)
        return code, calls

    def test_two_successes_reset_automatically_but_each_demo_requires_s(self):
        code, calls = self.run_collection(['success', 'success'])
        self.assertEqual(code, 0)
        self.assertEqual([c.purpose for c in calls], ['task', 'reset', 'task', 'reset'])
        self.assertEqual([c.auto_start for c in calls], [False, True, False, True])
        self.assertTrue(all(c.buffers is None for c in calls if c.purpose == 'reset'))
        self.assertEqual(len({c.output for c in calls}), 4)

    def test_failure_abort_require_s_and_cancelled_reset_stops_batch(self):
        code, calls = self.run_collection(['failure', 'aborted', 'success'])
        self.assertEqual(code, 0)
        self.assertEqual(self.resume_count, 2)
        self.assertEqual([c.auto_start for c in calls if c.purpose == 'task'], [False, True, True])
        code, calls = self.run_collection(['success', 'success'], 'automatic_retreat_cancelled')
        self.assertEqual(code, 1)
        self.assertEqual(len(calls), 2)

    def test_y_during_transition_cuts_raw_frames_and_keeps_success(self):
        from luoshi_env.episodes import Journal, episode_rows
        from luoshi_env.session import record
        from luoshi_env.session_config import ROOT, load
        started = []
        class Keys:
            def poll(self):
                if not started:
                    return ['s']
                return ['y'] if time.monotonic()-started[0] >= .32 else []
            def close(self):
                pass
        def journal(*args, **kwargs):
            started.append(time.monotonic())
            return Journal(*args, **kwargs)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = SimpleNamespace(backend='synthetic', mode='demo', policy='none', checkpoint=None,
                buffers=root/'replay', output=root/'demo', scripted=False, mouse_path=None,
                seconds=5, ending='success', sdk_root=ROOT/'unused-sdk',
                preview_camera='wrist_left', preview_port=39216)
            config = load(ROOT/'configs/luoshi_session/insertion-v5.example.json')
            with patch('luoshi_env.session.TerminalKeys', Keys), \
                    patch('luoshi_env.session.mouse_process', fake_operator), \
                    patch('luoshi_env.session.Journal', journal):
                self.assertEqual(record(args, config), 0)
            report = json.loads((args.output/'report.json').read_text())
            self.assertEqual(report['termination_key'], 'y')
            _, final, rows = episode_rows(args.output/'episode')
            self.assertEqual(final['outcome'], 'success')
            self.assertEqual(sum(row['rewards'] for row in rows), 1)
            self.assertGreater(len(rows), 0)
            frames = [json.loads(line) for line in (args.output/'wrist_left/frames.jsonl').read_text().splitlines()]
            self.assertTrue(all(f['host_received_monotonic_ns'] <= report['recording_cutoff_monotonic_ns'] for f in frames))


if __name__ == '__main__':
    unittest.main()
