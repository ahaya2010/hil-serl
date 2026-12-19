"""Persistent boundaries, disk durability and failure propagation; synthetic only."""
import json
from pathlib import Path
from queue import Queue, Full
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from luoshi_env.async_recording import send
from luoshi_env.capture import FrameSink
from luoshi_env.continuous_collection import make_reset_args, next_phase
from luoshi_env.episodes import episode_rows
from luoshi_env.session_config import load
from luoshi_env.session_models import ReusableRecorder
from usb_insertion.timing import Sample

ROOT = Path(__file__).resolve().parents[1]


class PersistentTests(unittest.TestCase):
    def test_robot_startup_failure_still_drains_camera_cleanup(self):
        def fail_begin(capture, *args):
            capture.error = 'robot:left: payload mismatch'
            raise RuntimeError(capture.error)
        with tempfile.TemporaryDirectory() as temporary:
            args = self.args(Path(temporary))
            recorder = ReusableRecorder()
            try:
                with patch('luoshi_env.persistent_capture.PersistentCapture.begin', fail_begin):
                    self.assertEqual(recorder(args, load(args.config)), 1)
            finally:
                recorder.close()
            report = json.loads((args.output/'report.json').read_text())
            self.assertIn('payload mismatch', report['error'])
            self.assertIn('wrist_left', report['children'])
            self.assertFalse(report['children']['wrist_left'].get('error'))
            self.assertEqual(report['steps'], 0)

    def args(self, root):
        return SimpleNamespace(output=root/'demo-one', config=ROOT/'configs/luoshi_session/insertion-v5.example.json',
            backend='synthetic', sdk_root=ROOT/'xcore', buffers=root/'replay', mode='demo', policy='none',
            checkpoint=None, scripted=True, mouse_path=None, seconds=5, ending='success',
            persistent_capture=True, reset_seconds=10, compress_raw=True)

    def test_two_episodes_reuse_robot_and_commit_only_tasks(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = self.args(root)
            config = load(args.config)
            target = np.eye(4); target[:3,3] = [.4, 0., .3]
            pose = root/'pose.json'
            pose.write_text(json.dumps(dict(schema='luoshi-reset-pose-v1', arm='left',
                tcp_in_base=target.tolist(), flange_T_tcp=np.eye(4).tolist())))
            config['arms']['left']['manual_reset_pose_path'] = str(pose)
            config['success_reset'] = dict(kind='withdraw_then_fixed', withdraw_distance_m=.03)
            recorder = ReusableRecorder()
            try:
                self.assertEqual(recorder(args, config), 0)
                process = recorder.capture.processes['left']
                first_pid = process.pid
                # y did not close the SDK worker; callback remains alive holding.
                first = json.loads((args.output/'report.json').read_text())
                self.assertTrue(first['children']['robot:left']['held_stationary'])
                self.assertFalse(first['children']['robot:left']['cleanup_confirmed'])
                self.assertEqual(next_phase(first, 0), 'reset')
                reset = make_reset_args(args, root/'resets/reset-one')
                self.assertEqual(recorder(reset, config), 0)
                reset_report = json.loads((reset.output/'report.json').read_text())
                self.assertIsNotNone(reset_report['automatic_fixed_translation_plan'])
                self.assertIsNotNone(reset_report['automatic_orientation_plan'])
                args.output, args.ending = root/'demo-two', 'failure'
                self.assertEqual(recorder(args, config), 0)
                self.assertEqual(first_pid, recorder.capture.processes['left'].pid)
                self.assertTrue(process.is_alive())
            finally:
                recorder.close()
            self.assertFalse(process.is_alive())
            self.assertEqual(len(list((root/'replay/commits').glob('*.json'))), 2)
            for name, outcome in [('demo-one','success'),('demo-two','failure')]:
                report = json.loads((root/name/'report.json').read_text())
                self.assertTrue(report['export_committed'])
                self.assertEqual(report['persistence_status'], 'durable')
                self.assertGreaterEqual(report['collection_timing']['boundary_to_handoff_s'], 0)
                persistence = json.loads((root/name/'persistence.json').read_text())
                self.assertGreaterEqual(persistence['timings']['compression_s'], 0)
                self.assertGreaterEqual(persistence['timings']['queue_wait_s'], 0)
                # Raw compression and force files are durable before passing.
                self.assertEqual(json.loads((root/name/'storage/compression-latest.json').read_text())['status'], 'passed')
                _, final, rows = episode_rows(root/name/'episode')
                self.assertEqual(final['outcome'], outcome)
                self.assertEqual(len(rows), 50)
                self.assertEqual(sum(r['rewards'] for r in rows), int(outcome=='success'))
                self.assertEqual(set(rows[0]['infos']['force_telemetry']['observation']['arms']), {'left'})
            self.assertFalse(json.loads((reset.output/'report.json').read_text())['export_committed'])

    def test_active_watchdog_still_stops_robot_and_retains_failed_run(self):
        from luoshi_env.persistent_capture import PersistentCapture
        from luoshi_env.session_config import deployment
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = self.args(root)
            args.output.mkdir()
            config = load(args.config)
            arms, _ = deployment(config, 'synthetic')
            capture = PersistentCapture(root/'runtime')
            try:
                capture.begin(args, arms, None)
                now = time.monotonic_ns()
                capture.commands['left'].put_nowait(dict(sequence=0, epoch=0, source='policy',
                    action=[0.,0.,.1,0.,0.,0.], sent_monotonic_ns=now))
                time.sleep(.4)  # Deliberately no main-loop heartbeat while active.
                with self.assertRaises(RuntimeError):
                    capture.check()
                self.assertTrue(capture.stop.is_set())
                report = dict(status='failed', purpose='task', export_committed=False,
                              outcome='aborted', error='watchdog test')
                # Finalize retained diagnostics without fabricating an episode.
                from luoshi_env.async_recording import send
                send(capture.disk.queue, capture.disk.failure, args.output, 'final', report=report,
                     cameras=[], robots=['left'], buffers=None, compress=False,
                     upload=dict(upload_success=False,upload_host=None,upload_root=None))
            finally:
                capture.close()
            self.assertFalse(capture.processes['left'].is_alive())
            self.assertFalse(json.loads((args.output/'report.json').read_text())['export_committed'])

    def test_frame_handoff_is_not_a_disk_commit_and_queue_is_bounded(self):
        from threading import Event
        with tempfile.TemporaryDirectory() as directory:
            queue, channel, failure = Queue(1), Queue(), Event()
            sink = FrameSink(Path(directory)/'wrist_left', 'wrist_left', channel,
                image_transform={}, defer_sync=True, disk_queue=queue, disk_failure=failure)
            rgb = np.zeros((128,128,3), np.uint8)
            sink.append(Sample('wrist_left', 1, 100, 1, 'ms', {'rgb':rgb}))
            self.assertFalse(list(sink.root.glob('*.npz')))
            self.assertFalse((sink.root/'summary.json').exists())
            with self.assertRaises(RuntimeError):
                sink.append(Sample('wrist_left', 2, 200, 2, 'ms', {'rgb':rgb}))
            failure.set()
            with self.assertRaises(RuntimeError):
                send(queue, failure, directory, 'journal_end', outcome='success', reason='y')

    def test_pending_without_confirmed_stationary_cannot_reset(self):
        report = dict(status='passed', outcome='success', persistent_capture=True,
            persistence_queued=True, held_stationary=False, export_committed=False,
            children={'robot:left': {'held_stationary':False, 'cleanup_confirmed':False}})
        self.assertEqual(next_phase(report,0), 'stop')

    def test_next_episode_frames_are_written_while_previous_compresses(self):
        from threading import Event, Thread
        from unittest.mock import patch
        from luoshi_env.async_recording import disk_process
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            queue, failure = Queue(), Event()
            compressing, release = Event(), Event()

            def slow_compression(_):
                compressing.set()
                if not release.wait(5):
                    raise RuntimeError('Test compression release timed out')

            final = dict(report=dict(status='passed', purpose='reset', export_committed=False),
                         cameras=[], robots=[], buffers=None, compress=True,
                         upload=dict(upload_success=False, upload_host=None, upload_root=None))
            with patch('luoshi_env.async_recording.signal.signal'), \
                    patch('luoshi_env.storage.compress_run', side_effect=slow_compression):
                (root/'first').mkdir()
                (root/'second').mkdir()
                worker = Thread(target=disk_process, args=(queue, failure, root))
                worker.start()
                try:
                    send(queue, failure, root/'first', 'final', **final)
                    self.assertTrue(compressing.wait(3))
                    send(queue, failure, root/'second', 'frame', name='wrist_left',
                         meta=dict(saved_index=0, file='wrist_left/frame-000000.npz'),
                         arrays=dict(rgb=np.zeros((128,128,3), np.uint8)))
                    frame = root/'second/wrist_left/frame-000000.npz'
                    deadline = time.monotonic() + 2
                    while not frame.exists() and time.monotonic() < deadline:
                        time.sleep(.01)
                    self.assertTrue(frame.exists(), 'Previous compression blocked next frame')
                    self.assertFalse((root/'first/persistence.json').exists())
                    send(queue, failure, root/'second', 'camera_end', name='wrist_left',
                         summary=dict(frames=1))
                    send(queue, failure, root/'second', 'final',
                         **dict(final, compress=False, cameras=['wrist_left']))
                finally:
                    release.set()
                    queue.put(None)
                    worker.join(5)
                self.assertFalse(worker.is_alive())
                self.assertFalse(failure.is_set())
