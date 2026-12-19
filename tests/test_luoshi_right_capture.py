"""Causality and durable image storage without opening devices."""

import json
from pathlib import Path
from queue import Queue
import tempfile
import unittest

import numpy as np

from luoshi_env.right_capture import FrameSink, ReceiptAligner
from usb_insertion.timing import Sample


class ReceiptTests(unittest.TestCase):
    def row(self, received, sequence=1, available=None):
        return dict(sequence=sequence, host_received_monotonic_ns=received,
                    host_available_monotonic_ns=received if available is None else available)

    def populated(self):
        aligner = ReceiptAligner()
        for source in ('robot', 'right_wrist', 'scene'):
            aligner.append(source, self.row(1_000_000_000), 1_001_000_000)
        return aligner

    def test_future_arrivals_and_uncommitted_images_are_not_selected(self):
        a = self.populated()
        a.append('right_wrist', self.row(1_010_000_000, 2, 1_040_000_000), 1_015_000_000)
        self.assertEqual(a.select(1_020_000_000)['cameras']['right_wrist']['sequence'], 1)
        self.assertEqual(a.select(1_045_000_000)['cameras']['right_wrist']['sequence'], 2)

    def test_ipc_delivery_must_precede_cutoff(self):
        a = self.populated()
        a.append('robot', self.row(1_010_000_000, 2), 1_030_000_000)
        self.assertEqual(a.select(1_020_000_000)['robot']['sequence'], 1)

    def test_stale_state_and_camera_skew_rejected(self):
        a = self.populated()
        with self.assertRaisesRegex(ValueError, 'Stale robot'):
            a.select(1_051_000_000)
        a.append('robot', self.row(1_060_000_000, 2), 1_061_000_000)
        a.append('right_wrist', self.row(1_060_000_000, 2), 1_061_000_000)
        with self.assertRaisesRegex(ValueError, 'skew'):
            a.select(1_065_000_000)

    def test_backward_receipt_rejected(self):
        a = self.populated()
        with self.assertRaises(ValueError):
            a.append('scene', self.row(1_000_000_000, 2), 1_010_000_000)

    def test_missing_sample_never_becomes_fabricated_zero(self):
        with self.assertRaisesRegex(ValueError, 'No causally'):
            ReceiptAligner().select(1_000_000_000)


class WriterTests(unittest.TestCase):
    def sample(self, sequence):
        return Sample('old_semantic_name', sequence, 1_000_000_000 + sequence * 33_000_000,
            float(sequence), 'camera_ms', dict(rgb=np.full((12,16,3),sequence,np.uint8),
            depth_raw=np.full((12,16),1000,np.uint16),depth_scale_m=.0001,
            calibration=dict(camera_model='test-D405',serial='synthetic')))

    def test_saved_frame_reopens_and_only_then_is_published(self):
        with tempfile.TemporaryDirectory() as temporary:
            channel = Queue()
            sink = FrameSink(Path(temporary)/'right_wrist','right_wrist',channel)
            sink.append(self.sample(1));sink.append(self.sample(3));sink.close()
            first, second = channel.get_nowait(), channel.get_nowait()
            self.assertEqual(first['payload']['source'],'right_wrist')
            self.assertEqual(second['payload']['missing_device_frame_ids'],1)
            for message in (first,second):
                payload=message['payload']
                with np.load(Path(temporary)/payload['file'],allow_pickle=False) as archive:
                    self.assertEqual(archive['rgb'].dtype,np.uint8)
                    self.assertEqual(archive['depth_raw'].dtype,np.uint16)
                    meta=json.loads(str(archive['metadata_json']))
                    self.assertEqual(meta['sequence'],payload['sequence'])
                    self.assertEqual(meta['camera_extra']['depth_scale_m'],.0001)
            self.assertEqual(json.loads((sink.root/'summary.json').read_text())['frames'],2)

    def test_writer_clock_regression_is_not_silently_committed(self):
        with tempfile.TemporaryDirectory() as temporary:
            sink = FrameSink(Path(temporary)/'right_wrist','right_wrist',Queue())
            sink.append(self.sample(2));sink.append(self.sample(1))
            with self.assertRaises(RuntimeError):sink.close()
            self.assertEqual(len(list(sink.root.glob('frame-*.npz'))),1)
            self.assertFalse((sink.root/'summary.json').exists())

    def test_zed_software_sequence_is_not_a_device_drop_counter(self):
        with tempfile.TemporaryDirectory() as temporary:
            channel = Queue()
            sink = FrameSink(Path(temporary)/'scene', 'scene', channel)
            for sequence in (1, 2):
                sample = Sample('side_policy', sequence, sequence * 100_000_000,
                    sequence * 100_000_000, 'zed_image_ns',
                    dict(rgb=np.zeros((12, 16, 3), np.uint8)))
                sink.append(sample)
            sink.close()
            channel.get_nowait()
            row = channel.get_nowait()['payload']
            self.assertEqual(row['sequence_kind'], 'software_counter')
            self.assertIsNone(row['missing_device_frame_ids'])
            self.assertEqual(row['device_frame_interval_ms'], 100.)


if __name__ == '__main__':
    unittest.main()
