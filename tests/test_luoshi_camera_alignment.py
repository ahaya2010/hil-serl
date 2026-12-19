"""Asynchronous cameras must be matched without future or stale observations."""

import json
from pathlib import Path
from queue import Queue
import tempfile
import unittest

import numpy as np

from luoshi_env.capture import FrameSink, TimelineAligner, CameraStreamDiscontinuity
from usb_insertion.timing import Sample


class CameraPairTests(unittest.TestCase):
    def append(self, aligner, source, milliseconds, sequence, available=None):
        received = 1_000_000_000 + round(milliseconds * 1e6)
        available = received if available is None else 1_000_000_000 + round(available * 1e6)
        row = dict(sequence=sequence, host_received_monotonic_ns=received,
                   host_available_monotonic_ns=available)
        aligner.append(source,row,available)

    def fixture(self, cameras=('wrist_left','scene')):
        return TimelineAligner(['left'],cameras)

    def test_latest_frames_52_ms_apart_use_close_saved_history(self):
        a = self.fixture()
        self.append(a,'robot:left',60,0)
        self.append(a,'wrist_left',0,0)
        self.append(a,'scene',-14,0)
        self.append(a,'scene',19,1)
        self.append(a,'scene',52.3,2)
        result = a.select(1_065_000_000)
        self.assertEqual(result['cameras']['scene']['sequence'],0)
        self.assertAlmostEqual(result['camera_receipt_skew_ms'],14.)
        self.assertEqual(result['robots']['left']['sequence'],0)

    def test_unpublished_close_frame_cannot_replace_a_delivered_frame(self):
        a=self.fixture()
        self.append(a,'robot:left',60,0)
        self.append(a,'wrist_left',10,0)
        self.append(a,'scene',-10,0)
        self.append(a,'scene',11,1,available=80)
        result=a.select(1_065_000_000)
        self.assertEqual(result['cameras']['scene']['sequence'],0)
        self.assertEqual(result['camera_receipt_skew_ms'],20.)

    def test_freshness_and_unmatchable_skew_are_still_rejected(self):
        a=self.fixture()
        self.append(a,'robot:left',110,0)
        self.append(a,'wrist_left',0,0)
        self.append(a,'scene',105,0)
        with self.assertRaisesRegex(ValueError,'Stale wrist_left'):
            a.select(1_115_000_000)
        b=self.fixture()
        self.append(b,'robot:left',60,0)
        self.append(b,'wrist_left',0,0)
        self.append(b,'scene',55,0)
        with self.assertRaisesRegex(ValueError,'skew'):
            b.select(1_065_000_000)

    def test_repeated_selection_never_rewinds_camera_frames(self):
        a=self.fixture(('wrist_left','scene','wrist_right'))
        previous={name:-1 for name in a.cameras}
        for tick in range(70):
            now=tick*10
            self.append(a,'robot:left',now,tick)
            for index,source in enumerate(a.cameras):
                if tick%3==index or not a.history[source]:
                    self.append(a,source,now,tick)
            result=a.select(1_000_000_000+now*1_000_000)
            for name,row in result['cameras'].items():
                self.assertGreaterEqual(row['sequence'],previous[name])
                previous[name]=row['sequence']
                self.assertLessEqual(row['parent_received_monotonic_ns'],result['cutoff_monotonic_ns'])
            self.assertLessEqual(result['camera_receipt_skew_ms'],50)


class WriterErrorTests(unittest.TestCase):
    def test_device_counter_restart_is_reported_as_stream_discontinuity(self):
        previous=(278,182972715200172,1793182401643.0864,'global_time')
        current=(14,182976466559440,1793182405369.5894,'global_time')
        error=CameraStreamDiscontinuity(previous,current)
        self.assertAlmostEqual(error.details['receipt_gap_ms'],3751.359268)
        self.assertTrue(error.details['frame_id_regressed'])
        self.assertFalse(error.details['device_time_regressed'])
        self.assertFalse(error.details['clock_changed'])

    def test_specific_failure_and_frame_identity_survive_shutdown(self):
        with tempfile.TemporaryDirectory() as temporary:
            sink=FrameSink(Path(temporary)/'wrist_left','wrist_left',Queue())
            for index in (2,1):
                sink.append(Sample('wrist_left',index,1_000_000_000+index*33_000_000,
                    float(index),'camera_ms',dict(rgb=np.zeros((12,16,3),np.uint8))))
            with self.assertRaisesRegex(RuntimeError,'previous=.*current='):
                sink.close()
            error=json.loads((sink.root/'writer-error.json').read_text())
            self.assertEqual(error['failure_kind'],'camera_stream_discontinuity')
            self.assertEqual(error['phase'],'validate_frame')
            self.assertEqual(error['previous'][0],2)
            self.assertEqual(error['current'][0],1)
            self.assertEqual(error['published_frames'],1)


if __name__=='__main__':
    unittest.main()
