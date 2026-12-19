import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from luoshi_env.episodes import file_hash
from luoshi_env.model_inputs import history_records
from luoshi_env.training_ranges import SCHEMA, FILENAME, load_ranges, apply_ranges, apply_buffers, apply_label_ranges
from luoshi_env.insertion_task import project_prefix


class TrainingRangesTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / 'commits').mkdir()
        self.marker = self.root / 'commits/demo.json'
        self.marker.write_text(json.dumps(dict(mode='demo', final=dict(steps=8, outcome='success'))))
        self.entry = dict(start_step=3, stop_exclusive=8, commit_sha256=file_hash(self.marker))
        self.spec = dict(schema=SCHEMA, episodes=dict(demo=self.entry))
        self.rows = [dict(infos=dict(episode_id='demo', step=i), actions=np.array([i]),
                          rewards=float(i==7), dones=i==7, masks=float(i!=7),
                          observations=dict(wrist_left=np.full((1,2,2,3), i, np.uint8)),
                          next_observations=dict(wrist_left=np.full((1,2,2,3), i+1, np.uint8)))
                     for i in range(8)]

    def test_source_identity_and_old_checkpoint_snapshot(self):
        (self.root/FILENAME).write_text(json.dumps(self.spec))
        self.assertEqual(load_ranges(self.root), self.spec)
        self.assertEqual(load_ranges(self.root, {}), {})
        self.marker.write_text(self.marker.read_text()+' ')
        with self.assertRaisesRegex(ValueError, 'commit changed'):
            load_ranges(self.root)

    def test_no_relabel_or_reindex_and_explicit_history_start(self):
        data = apply_buffers(dict(buffer=self.rows, demo_buffer=self.rows, intervention_buffer=[]), self.spec)
        rows = data['demo_buffer']
        self.assertEqual([r['infos']['step'] for r in rows], list(range(3,8)))
        self.assertNotIn('training_start_step', self.rows[3]['infos'])
        self.assertEqual(rows[-1]['rewards'], 1)
        self.assertTrue(rows[-1]['dones'])
        histories = history_records(rows, 4, ['wrist_left'])
        np.testing.assert_array_equal(histories[0]['observations']['wrist_left'][:,0,0,0], [3]*4)
        np.testing.assert_array_equal(histories[3]['observations']['wrist_left'][:,0,0,0], [3,4,5,6])
        with self.assertRaises(ValueError):
            history_records(self.rows[3:], 4, ['wrist_left'])
        with self.assertRaises(ValueError):
            history_records(rows[:1]+rows[2:], 4, ['wrist_left'])

    def test_insertion_prefix_is_applied_in_original_coordinates_first(self):
        prefix = project_prefix(self.rows, dict(eligible=True, stop_exclusive=6,
                                outcome='success', reward_source='test'))
        result = apply_ranges(prefix, self.spec)
        self.assertEqual([r['infos']['step'] for r in result], [3,4,5])
        self.assertEqual([r['rewards'] for r in result], [0,0,1])
        self.assertEqual(result[-1]['masks'], 0)

    def test_classifier_complement_cannot_reintroduce_removed_frames(self):
        from luoshi_env.visual_reward import complete_insertion_ranges
        labels = [dict(start=5, end=7, label='inserted')]
        intervals = complete_insertion_ranges(labels, 8)
        clipped = apply_label_ranges('demo', intervals, self.spec)
        self.assertEqual(clipped, [dict(start=3, end=5, label='not_inserted'),
                                  dict(start=5, end=7, label='inserted'),
                                  dict(start=7, end=8, label='not_inserted')])
        self.assertEqual(intervals[0]['start'], 0)
        self.assertEqual(apply_label_ranges('demo', intervals, {}), intervals)
        with self.assertRaisesRegex(ValueError, 'conflicts with inserted'):
            apply_label_ranges('demo', [dict(start=2, end=5, label='inserted')], self.spec)
        with self.assertRaisesRegex(ValueError, 'removes all'):
            apply_label_ranges('demo', [dict(start=0, end=2, label='not_inserted')], self.spec)


if __name__ == '__main__':
    unittest.main()
