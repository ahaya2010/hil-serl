"""Snapshot preview must stop cameras and avoid recording a continuous stream."""
import importlib.util
import json
from contextlib import nullcontext
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from usb_insertion.timing import Sample

spec = importlib.util.spec_from_file_location(
    'snapshot_tools', Path(__file__).resolve().parents[1]/'scripts/luoshi_camera_tools.py')
camera_tools = importlib.util.module_from_spec(spec)
spec.loader.exec_module(camera_tools)


class SnapshotTests(unittest.TestCase):
    def test_one_frame_per_camera_and_preview_after_shutdown(self):
        config = dict(cameras={name: dict(kind=kind, serial_env=env,
                      raw_size=[20,16], crop_xyxy=[2,2,14,14]) for name,kind,env in
                      [('wrist','realsense','TEST_WRIST'),('scene','zed','TEST_SCENE')]})
        closed = []

        def factory(sink, serial, **kwargs):
            for i in range(20):
                sink.append(Sample('test', i, 100+i, float(i), 'test_clock',
                                   dict(rgb=np.full((16,20,3), i, np.uint8))))
            return SimpleNamespace(check=lambda: None, close=lambda: closed.append(serial))

        with tempfile.TemporaryDirectory() as tmp, \
                patch.dict('os.environ', TEST_WRIST='test1', TEST_SCENE='test2'), \
                patch.object(camera_tools, 'hardware_session', side_effect=lambda _: nullcontext()), \
                patch('usb_insertion.sources.realsense_worker', side_effect=factory), \
                patch('usb_insertion.sources.zed_worker', side_effect=factory):
            output=Path(tmp)/'snapshot'
            self.assertEqual(camera_tools.snapshot(config,output), 0)
            self.assertEqual(set(closed), {'test1','test2'})
            self.assertEqual(len(list(output.rglob('*.npz'))), 2)
            self.assertTrue((output/'preview/comparison.png').is_file())
            with np.load(output/'scene/frame-000000.npz') as frame:
                np.testing.assert_array_equal(frame['rgb'], np.full((16,20,3),19,np.uint8))
                self.assertEqual(frame['policy_rgb'].shape, (128,128,3))

    def test_worker_failure_stops_camera_and_never_reports_success(self):
        closed=[]
        def check():
            raise RuntimeError('camera disconnected')
        worker=SimpleNamespace(check=check, close=lambda: closed.append(True))
        config=dict(cameras={'scene':dict(kind='zed',serial_env='TEST_SCENE')})
        with tempfile.TemporaryDirectory() as tmp, \
                patch.dict('os.environ',TEST_SCENE='test'), \
                patch.object(camera_tools,'hardware_session',side_effect=lambda _:nullcontext()), \
                patch('usb_insertion.sources.zed_worker',return_value=worker):
            output=Path(tmp)/'failed'
            self.assertEqual(camera_tools.snapshot(config,output),1)
            self.assertEqual(closed,[True])
            self.assertEqual(json.loads((output/'report.json').read_text())['status'],'failed')
            self.assertFalse(list(output.rglob('*.npz')))


if __name__ == '__main__':
    unittest.main()
