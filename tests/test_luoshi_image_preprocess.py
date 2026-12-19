"""ROI geometry, durable asynchronous publication and policy/replay parity."""
import json
from pathlib import Path
from queue import Queue
import tempfile
from threading import Event, get_ident
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from luoshi_env.capture import FrameSink
from luoshi_env.episodes import observation, digest
from luoshi_env.images import camera_preprocess, policy_image
from luoshi_env.session_config import load, deployment, contract
from usb_insertion.timing import Sample

ROOT = Path(__file__).resolve().parents[1]


class ImagePreprocessTests(unittest.TestCase):
    def image(self):
        y,x=np.mgrid[:480,:640]
        return np.stack((x%256,y%256,(x+y)%256),axis=-1).astype(np.uint8)

    def spec(self):
        return camera_preprocess(dict(raw_size=[640,480],crop_xyxy=[220,80,460,320]))

    def test_fixed_pixel_crop_not_full_frame_or_transpose(self):
        rgb=self.image();before=rgb.copy()
        result=policy_image(rgb,self.spec())
        expected=cv2.resize(rgb[80:320,220:460],(128,128),interpolation=cv2.INTER_AREA)
        np.testing.assert_array_equal(result,expected)
        np.testing.assert_array_equal(rgb,before)
        self.assertFalse(np.array_equal(result,policy_image(rgb)))

    def test_invalid_bounds_and_changed_sensor_resolution_rejected(self):
        for box in ([0,0,641,100],[10,20,5,30],[0.,0,20,20],[0,0,20]):
            with self.assertRaises(ValueError):
                camera_preprocess(dict(raw_size=[640,480],crop_xyxy=box))
        with self.assertRaisesRegex(ValueError,'raw size'):
            policy_image(np.zeros((720,1280,3),np.uint8),self.spec())

    def test_crop_identity_changes_checkpoint_and_buffer_contract(self):
        config=load(ROOT/'configs/luoshi_session/insertion.example.json')
        arms,cameras=deployment(config,'synthetic')
        before=contract(config,'synthetic',arms,cameras)
        cameras['wrist_left'].update(raw_size=[640,480],crop_xyxy=[221,80,461,320])
        self.assertNotEqual(digest(before),digest(contract(config,'synthetic',arms,cameras)))

    def test_async_writer_preserves_raw_and_publishes_only_after_save(self):
        with tempfile.TemporaryDirectory() as tmp:
            channel=Queue();entered=Event();release=Event();threads=[]
            save=np.savez
            def blocked_save(*args,**kwargs):
                threads.append(get_ident());entered.set()
                if not release.wait(3):raise RuntimeError('test writer not released')
                return save(*args,**kwargs)
            sink=FrameSink(Path(tmp)/'wrist_left','wrist_left',channel,image_transform=self.spec())
            rgb=self.image();depth=np.full((480,640),1234,np.uint16)
            with patch('luoshi_env.capture.np.savez',side_effect=blocked_save):
                try:
                    sink.append(Sample('wrist_left',1,1_000_000_000,1.,'camera_ms',dict(rgb=rgb,depth_raw=depth)))
                    self.assertTrue(entered.wait(3))
                    self.assertNotEqual(threads[0],get_ident())
                    self.assertTrue(channel.empty())
                finally:
                    release.set();sink.close()
            event=channel.get_nowait()
            with np.load(Path(tmp)/event['payload']['file'],allow_pickle=False) as frame:
                np.testing.assert_array_equal(frame['rgb'],rgb)
                np.testing.assert_array_equal(frame['depth_raw'],depth)
                np.testing.assert_array_equal(frame['policy_rgb'],policy_image(rgb,self.spec()))
                np.testing.assert_array_equal(event['policy_rgb'],frame['policy_rgb'])
            self.assertNotIn('policy_rgb',event['payload'])
            json.dumps(event['payload'])

    def test_live_observation_uses_small_cache_without_reading_disk(self):
        rgb=self.image();image=policy_image(rgb,self.spec());name='wrist_left';file=name+'/frame.npz'
        task=dict(arm_order=['left'],images={name:dict(preprocess=self.spec())})
        aligned=dict(robots={'left':dict(q=[0.]*7,dq=[0.]*7,tcp=np.eye(4).tolist())},
                     cameras={name:dict(file=file,image_preprocess=self.spec())})
        with patch('luoshi_env.episodes.np.load',side_effect=AssertionError('Hot loop disk read')):
            obs=observation('/nonexistent',aligned,task,{name:{file:image}})
        np.testing.assert_array_equal(obs[name][0],image)
        self.assertEqual(obs['state'].shape,(1,23))
        aligned['cameras'][name]['image_preprocess']={}
        with self.assertRaisesRegex(ValueError,'preprocessing differs'):
            observation('/nonexistent',aligned,task,{name:{file:image}})

    def test_legacy_full_frame_resize_still_matches(self):
        rgb=self.image()
        np.testing.assert_array_equal(policy_image(rgb),cv2.resize(rgb,(128,128),interpolation=cv2.INTER_AREA))


if __name__=='__main__':
    unittest.main()
