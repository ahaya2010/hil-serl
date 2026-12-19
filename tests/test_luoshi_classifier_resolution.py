import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from luoshi_env.classifier_images import classifier_input_spec, raw_observation
from luoshi_env.images import camera_preprocess, policy_image
from luoshi_env.visual_reward_training import check_resume_contract


class ClassifierResolutionTests(unittest.TestCase):
    def test_uses_aligned_raw_and_rejects_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            rgb=np.random.default_rng(4).integers(0,256,(480,640,3),dtype=np.uint8)
            np.savez(root/'frame.npz',rgb=rgb)
            spec=camera_preprocess(dict(raw_size=[640,480],crop_xyxy=[220,80,460,320]))
            contract={'images':{'wrist_left':{'preprocess':spec}}}
            ref=dict(file='frame.npz',image_preprocess=spec,sequence=5)
            frame=dict(metadata_json=np.array(json.dumps({'observation_timing':{'cameras':{'wrist_left':ref}}})),
                       obs_wrist_left=policy_image(rgb,spec)[None])
            result,evidence=raw_observation(root,frame,contract,['wrist_left'],224)
            expected=cv2.resize(rgb[80:320,220:460],(224,224),interpolation=cv2.INTER_AREA)
            np.testing.assert_array_equal(result['wrist_left'][0],expected)
            self.assertTrue(evidence['wrist_left']['reproduces_128'])
            frame['obs_wrist_left']=np.zeros_like(frame['obs_wrist_left'])
            with self.assertRaisesRegex(ValueError,'does not reproduce'):
                raw_observation(root,frame,contract,['wrist_left'],224)
            self.assertTrue(classifier_input_spec(contract,['wrist_left'],224)['offline_only'])

    def test_cannot_resume_old_size(self):
        with self.assertRaisesRegex(ValueError,'resolution differs'):
            check_resume_contract({'classifier_input':{'size':224}}, {}, {}, 32)


if __name__=='__main__':
    unittest.main()
