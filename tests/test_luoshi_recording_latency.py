"""Keep frame publication off fsync, but never export an unsynced session."""
import gc
import itertools
import json
from pathlib import Path
from queue import Queue
from threading import Event
import sys
import tempfile
import time
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from luoshi_env.capture import FrameSink
from luoshi_env.episodes import SCHEMA, digest, episode_rows
from luoshi_env.realtime_python import realtime_python
from usb_insertion.recording import EpisodeWriter
from usb_insertion.timing import Sample
from usb_insertion.sources import zed_worker


class RecordingLatencyTests(unittest.TestCase):
    def sample(self, index):
        return Sample('wrist_left', index, time.monotonic_ns(), float(index), 'camera_ms',
                      dict(rgb=np.full((12, 16, 3), index, np.uint8)))

    def test_fsync_is_not_on_frame_publication_path_and_close_is_durable(self):
        with tempfile.TemporaryDirectory() as tmp:
            channel = Queue()
            sink = FrameSink(Path(tmp)/'wrist_left', 'wrist_left', channel, defer_sync=True)
            # A filesystem synchronization stall must not delay active frames.
            # Raising is deterministic: any fsync on this path makes this fail.
            with patch('luoshi_env.capture.os.fsync', side_effect=OSError('sync blocked')):
                for index in range(3):
                    sink.append(self.sample(index))
                    channel.get(timeout=2)
                self.assertFalse(sink.durable)
            sink.close()
            for index in range(3):
                with np.load(sink.root/f'frame-{index:06d}.npz', allow_pickle=False) as archive:
                    np.testing.assert_array_equal(archive['rgb'], index)
            summary = json.loads((sink.root/'summary.json').read_text())
            self.assertTrue(summary['durable'])
            self.assertEqual(summary['storage_sync'], 'on_close')
            self.assertEqual(summary['frames'], 3)

    def test_slow_raw_write_does_not_block_fresh_publication_or_reuse_pixels(self):
        with tempfile.TemporaryDirectory() as tmp:
            channel, entered, release = Queue(), Event(), Event()
            sink = FrameSink(Path(tmp)/'wrist_left', 'wrist_left', channel, defer_sync=True)
            save = np.savez
            def slow_save(*args, **kwargs):
                entered.set()
                if not release.wait(3):
                    raise RuntimeError('test disk not released')
                return save(*args, **kwargs)
            with patch('luoshi_env.capture.np.savez', side_effect=slow_save):
                try:
                    sample = self.sample(1)
                    sink.append(sample)
                    self.assertTrue(entered.wait(2))
                    sample.data['rgb'][:] = 99
                    sink.append(self.sample(2))
                    first, second = channel.get(timeout=2), channel.get(timeout=2)
                    self.assertLess(first['payload']['host_available_monotonic_ns'],
                                    second['payload']['host_available_monotonic_ns'])
                    self.assertFalse((sink.root/'frame-000000.npz').exists())
                finally:
                    release.set()
                    sink.close()
            with np.load(sink.root/'frame-000000.npz', allow_pickle=False) as archive:
                np.testing.assert_array_equal(archive['rgb'], 1)

    def test_full_raw_queue_is_explicit_failure_not_silent_drop(self):
        with tempfile.TemporaryDirectory() as tmp:
            channel, entered, release = Queue(), Event(), Event()
            sink = FrameSink(Path(tmp)/'wrist_left', 'wrist_left', channel, capacity=1, defer_sync=True)
            save = np.savez
            def slow_save(*args, **kwargs):
                entered.set()
                if not release.wait(3):
                    raise RuntimeError('test disk not released')
                return save(*args, **kwargs)
            with patch('luoshi_env.capture.np.savez', side_effect=slow_save):
                try:
                    sink.append(self.sample(1))
                    self.assertTrue(entered.wait(2))
                    sink.append(self.sample(2))
                    with self.assertRaisesRegex(RuntimeError, 'queue full'):
                        sink.append(self.sample(3))
                finally:
                    release.set()
                    with self.assertRaisesRegex(RuntimeError, 'queue full'):
                        sink.close()
            self.assertFalse((sink.root/'summary.json').exists())

    def test_failed_final_camera_sync_cannot_publish_success_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            channel = Queue()
            sink = FrameSink(Path(tmp)/'wrist_left', 'wrist_left', channel, defer_sync=True)
            sink.append(self.sample(1))
            channel.get(timeout=2)
            with patch('luoshi_env.capture.os.fsync', side_effect=OSError('disk sync failed')):
                with self.assertRaisesRegex(RuntimeError, 'disk sync failed'):
                    sink.close()
            self.assertFalse((sink.root/'summary.json').exists())
            self.assertFalse(sink.durable)

    def test_step_sync_deferred_but_final_marker_never_precedes_sync(self):
        with tempfile.TemporaryDirectory() as tmp:
            writer = EpisodeWriter(Path(tmp)/'episode', {}, defer_sync=True)
            with patch('usb_insertion.recording.os.fsync', side_effect=OSError('sync unavailable')):
                writer.append(dict(action=np.zeros(6)), dict(timing={}, command={}))
                with self.assertRaisesRegex(OSError, 'sync unavailable'):
                    writer.finish('success', 'test')
            self.assertFalse((writer.directory/'episode.json').exists())
            writer.finish('success', 'test')
            self.assertTrue((writer.directory/'episode.json').exists())

    def test_unsynced_camera_or_steps_rejected_before_replay_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            episode = root/'episode'
            episode.mkdir()
            task = dict(images={'wrist_left': {}})
            (episode/'session.json').write_text(json.dumps(dict(
                schema=SCHEMA, contract=task, contract_sha256=digest(task),
                recording_durability='fsync_on_close_v1')))
            with self.assertRaisesRegex(ValueError, 'final disk sync'):
                episode_rows(episode)
            (episode/'episode.json').write_text(json.dumps(dict(outcome='success', steps=0)))
            with self.assertRaisesRegex(ValueError, 'Camera final disk sync'):
                episode_rows(episode)
            camera = root/'wrist_left'
            camera.mkdir()
            (camera/'summary.json').write_text(json.dumps(dict(status='passed', durable=False, storage_sync='on_close')))
            with self.assertRaisesRegex(ValueError, 'Camera final disk sync'):
                episode_rows(episode)


class PythonRealtimeTests(unittest.TestCase):
    def test_runtime_restored_after_error(self):
        previous_gc, previous_interval = gc.isenabled(), sys.getswitchinterval()
        with self.assertRaisesRegex(RuntimeError, 'test exit'):
            with realtime_python() as diagnostics:
                self.assertFalse(gc.isenabled())
                self.assertLessEqual(sys.getswitchinterval(), .001)
                self.assertFalse(diagnostics['cyclic_gc_during_rt'])
                raise RuntimeError('test exit')
        self.assertEqual(gc.isenabled(), previous_gc)
        self.assertEqual(sys.getswitchinterval(), previous_interval)

    def test_already_disabled_gc_is_not_enabled_on_exit(self):
        previous_gc = gc.isenabled()
        gc.disable()
        try:
            with realtime_python():
                self.assertFalse(gc.isenabled())
            self.assertFalse(gc.isenabled())
        finally:
            if previous_gc:
                gc.enable()


class ZedRepeatedFrameTests(unittest.TestCase):
    def capture(self, stamps):
        timestamps = iter([*range(1, 16), *stamps])
        state = dict(timestamp=0, retrieves=0, closed=False)
        def grab():
            state['timestamp'] = next(timestamps)
            return 0
        camera = NS(open=lambda init: 0, grab=grab,
                    get_timestamp=lambda ref: NS(get_nanoseconds=lambda: state['timestamp']),
                    close=lambda: state.update(closed=True))
        def retrieve(*args):
            state['retrieves'] += 1
            return 0
        camera.retrieve_image = retrieve
        sdk = ModuleType('pyzed.sl')
        sdk.Camera = lambda: camera
        sdk.InitParameters = lambda: NS()
        sdk.Mat = lambda: NS(get_data=lambda: np.zeros((12, 16, 4), np.uint8))
        sdk.ERROR_CODE = NS(SUCCESS=0)
        sdk.RESOLUTION = NS(HD720=1)
        sdk.DEPTH_MODE = NS(NONE=0)
        sdk.TIME_REFERENCE = NS(IMAGE=0)
        sdk.VIEW = NS(LEFT=0)
        sdk.MEM = NS(CPU=0)
        package = ModuleType('pyzed')
        package.sl = sdk
        rows = []
        with patch.dict(sys.modules, {'pyzed': package, 'pyzed.sl': sdk}), \
                patch('usb_insertion.sources._configure_zed_image', return_value={}), \
                patch('usb_insertion.sources.zed_calibration', return_value={}):
            worker = zed_worker(NS(append=rows.append))
            worker.thread.join(timeout=2)
            self.assertFalse(worker.thread.is_alive())
        self.assertTrue(state['closed'])
        return rows, state, worker.error

    def test_repeated_sdk_image_is_not_published_with_a_new_receipt(self):
        rows, state, error = self.capture([16, 16, 17])
        self.assertIsInstance(error, StopIteration)
        self.assertEqual([r.device_time for r in rows], [16, 17])
        self.assertEqual([r.sequence for r in rows], [0, 1])
        self.assertEqual(state['retrieves'], 2)
        self.assertEqual(rows[-1].data['repeated_grabs_skipped'], 1)

    def test_real_timestamp_regression_still_fails(self):
        rows, state, error = self.capture([16, 14, 17])
        self.assertRegex(str(error), 'timestamp regressed')
        self.assertEqual([r.device_time for r in rows], [16])

    def test_frozen_sdk_stream_is_not_kept_alive_by_repeated_grabs(self):
        ticks = itertools.count(1_000_000_000, 100_000_000)
        with patch('usb_insertion.sources.time.monotonic_ns', side_effect=lambda: next(ticks)):
            rows, state, error = self.capture([16]*10)
        self.assertRegex(str(error), 'timestamp frozen')
        self.assertEqual([r.device_time for r in rows], [16])


if __name__ == '__main__':
    unittest.main()
