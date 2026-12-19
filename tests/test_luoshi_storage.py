import json
from pathlib import Path
from queue import Queue
from threading import Event
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

from luoshi_env.capture import FrameSink
from luoshi_env.storage import repack_frame
from usb_insertion.timing import Sample


class StorageTests(unittest.TestCase):
    def test_lossless_repack_preserves_all_npy_bytes_and_is_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'frame-000000.npz'
            np.savez(path, rgb=np.zeros((80,120,3),np.uint8),
                     depth_raw=np.full((80,120),1234,np.uint16),
                     metadata_json=np.asarray('{"device_time": 1.25}'))
            with zipfile.ZipFile(path) as z:
                before = {k:z.read(k) for k in z.namelist()}
            with (Path(tmp)/'journal').open('a+') as journal:
                result = repack_frame(path,journal)
                self.assertGreater(result['saved_bytes'],0)
                self.assertEqual(repack_frame(path,journal)['status'],'already_compressed')
            with zipfile.ZipFile(path) as z:
                self.assertEqual(before,{k:z.read(k) for k in z.namelist()})
            with np.load(path,allow_pickle=False) as z:
                self.assertEqual(z['depth_raw'][0,0],1234)

    def test_failed_verification_keeps_original(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'frame-000000.npz'
            np.savez(path,rgb=np.zeros((20,20,3),np.uint8))
            original = path.read_bytes()
            actual = zipfile.ZipFile.read
            def damaged(archive,*args,**kwargs):
                data = actual(archive,*args,**kwargs)
                return data+b'x' if str(archive.filename).endswith('.compressing') else data
            with (Path(tmp)/'journal').open('a') as journal:
                with patch('zipfile.ZipFile.read',damaged), self.assertRaises(ValueError):
                    repack_frame(path,journal)
            self.assertEqual(original,path.read_bytes())
            self.assertFalse(list(Path(tmp).glob('*.compressing')))

    def test_waiting_does_not_write_frames_and_start_saves_bounded_preroll(self):
        with tempfile.TemporaryDirectory() as tmp:
            channel, gate = Queue(), Event()
            sink = FrameSink(Path(tmp)/'scene','scene',channel,defer_sync=True,
                             recording_event=gate)
            def sample(i):
                return Sample('scene',i,(i+1)*1000000,float(i),'clock',
                              {'rgb':np.full((12,16,3),i,np.uint8)})
            for i in range(40):
                sink.append(sample(i))
                self.assertTrue(channel.get()['payload']['preview_only'])
            self.assertEqual(len(sink.pre_roll),6)
            self.assertFalse(list(sink.root.glob('frame-*.npz')))
            gate.set()
            sink.append(sample(40))
            sink.close()
            self.assertEqual(sink.count,7)
            for index,i in enumerate(range(34,41)):
                event = channel.get()
                self.assertNotIn('preview_only',event['payload'])
                with np.load(sink.root/f'frame-{index:06d}.npz',allow_pickle=False) as z:
                    self.assertTrue(np.all(z['rgb']==i))
                    self.assertEqual(json.loads(str(z['metadata_json']))['saved_index'],index)

    def test_quit_before_start_writes_no_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            sink=FrameSink(Path(tmp)/'scene','scene',Queue(),defer_sync=True,recording_event=Event())
            sink.append(Sample('scene',0,1,1.,'clock',{'rgb':np.zeros((12,16,3),np.uint8)}))
            sink.close()
            self.assertFalse(list(sink.root.glob('frame-*.npz')))
            self.assertTrue(sink.durable)


if __name__ == '__main__':
    unittest.main()
