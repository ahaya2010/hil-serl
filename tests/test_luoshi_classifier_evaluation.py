import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from luoshi_env.visual_reward import classifier_split, complete_insertion_ranges
from luoshi_env.classifier_evaluation import export_test_errors


class EvaluationTests(unittest.TestCase):
    def test_exact_five_to_one_whole_episode_split(self):
        entries=[dict(episode_id=str(i),ranges=complete_insertion_ranges([dict(start=2,end=4,label='inserted')],5)) for i in range(60)]
        groups=classifier_split(entries,validation_episodes=0,test_episodes=10)
        self.assertEqual({k:len(v) for k,v in groups.items()},{'train':50,'test':10})
        self.assertFalse({e['episode_id'] for e in groups['train']} & {e['episode_id'] for e in groups['test']})
        self.assertEqual(groups,classifier_split(entries,validation_episodes=0,test_episodes=10))
        with self.assertRaises(ValueError):classifier_split(entries,validation_episodes=0,test_episodes=0)

    def test_errors_preserve_original_steps_images_and_strict_threshold(self):
        import cv2
        with tempfile.TemporaryDirectory() as root:
            output=Path(root)/'evaluation'
            rgb=np.zeros((4,1,3,3,3),np.uint8);rgb[:,:,:,:,0]=219
            summary=export_test_errors(output,[.85,.9,.2,.95],[0,0,1,1],['demo']*4,[80,81,83,84],
                                      {'wrist_left':rgb},.85,checkpoint='fixture',runs={'demo':root})
            self.assertEqual(summary['metrics']['accuracy'],.5)
            self.assertEqual(summary['metrics']['fp'],1);self.assertEqual(summary['metrics']['fn'],1)
            errors=json.loads((output/'errors.json').read_text())
            self.assertEqual([e['step'] for e in errors],[81,83])
            saved=cv2.cvtColor(cv2.imread(str(output/errors[0]['images']['wrist_left'])),cv2.COLOR_BGR2RGB)
            np.testing.assert_array_equal(saved,rgb[1,0])
            self.assertIn('false_positive',(output/'index.html').read_text())

if __name__=='__main__':unittest.main()
