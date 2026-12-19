"""Reviewed labels, causal context and reproducible correction quotas."""
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from luoshi_env.corrections import correction_rows, review_spec, sample_bc
from luoshi_env.episodes import file_hash
from luoshi_env.learning import load_dataset


class CorrectionTests(unittest.TestCase):
    def rows(self):
        rows=[]
        for i in range(7):
            obs=dict(state=np.zeros((1,23)),image=np.full((1,4,4,3),i,np.uint8))
            nxt=dict(state=np.zeros((1,23)),image=np.full((1,4,4,3),i+1,np.uint8))
            rows.append(dict(observations=obs,next_observations=nxt,actions=np.zeros(6),
                infos=dict(episode_id='online',step=i,action_source='human' if i in (3,4,6) else 'policy',takeover_id=1)))
        return rows

    def spec(self):
        return dict(schema='luoshi-bc-corrections-v1',entries=[dict(episode_id='online',
            decision='include',reason='reviewed',commit_sha256='0'*64,ranges=[[3,5],[6,7]])])

    def test_history_before_selection_and_sparse_fragments(self):
        rows=self.rows();spec=self.spec();man=[dict(episode_id='online',mode='online',final=dict(outcome='success'))]
        actual=correction_rows(rows,man,spec,3,('image',))
        self.assertEqual([r['infos']['step'] for r in actual],[3,4,6])
        np.testing.assert_array_equal(actual[0]['observations']['image'][:,0,0,0],[1,2,3])
        np.testing.assert_array_equal(actual[2]['observations']['image'][:,0,0,0],[4,5,6])
        np.testing.assert_array_equal(actual[2]['next_observations']['image'][:,0,0,0],[5,6,7])
        with self.assertRaisesRegex(ValueError,'contiguous'):correction_rows(rows[1:],man,spec,3,('image',))

    def test_reject_policy_prepolicy_out_of_bounds_and_incomplete(self):
        rows=self.rows();man=[dict(episode_id='online',mode='online',final=dict(outcome='success'))]
        for bounds in ([[2,4]],[[6,8]]):
            spec=self.spec();spec['entries'][0]['ranges']=bounds
            with self.assertRaises(ValueError):correction_rows(rows,man,spec,3,('image',))
        rows[3]['infos']['takeover_id']=0
        with self.assertRaisesRegex(ValueError,'pre-policy'):correction_rows(rows,man,self.spec(),3,('image',))
        man[0]['final']['outcome']='aborted'
        with self.assertRaisesRegex(ValueError,'completed'):correction_rows(self.rows(),man,self.spec(),3,('image',))

    def test_review_and_commit_hash_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'commits').mkdir()
            ids=['train','val','test','online','excluded']
            for eid in ids:(root/'commits'/f'{eid}.json').write_text(json.dumps(dict(episode_id=eid)))
            split=dict(training_episode_ids=['train'],validation_episode_ids=['val'],test_episode_ids=['test'],
                commit_sha256={e:file_hash(root/'commits'/f'{e}.json') for e in ids[:3]})
            spec=self.spec();spec['entries'][0]['commit_sha256']=file_hash(root/'commits/online.json')
            spec['entries'].append(dict(episode_id='excluded',decision='exclude',reason='unclear recovery',
                ranges=[],commit_sha256=file_hash(root/'commits/excluded.json')))
            path=root/'review.json';path.write_text(json.dumps(spec));review_spec(path,split)
            args=SimpleNamespace(buffers=root,allow_synthetic=False)
            with patch('luoshi_env.learning.read_buffers',return_value={}) as reader:
                load_dataset(args,split,spec)
            self.assertEqual(reader.call_args.kwargs['episode_ids'],{'train','val','online'})
            (root/'commits/online.json').write_text('{}')
            with self.assertRaisesRegex(ValueError,'changed'):load_dataset(args,split,spec)
            spec['entries'][0]['episode_id']='test';path.write_text(json.dumps(spec))
            with self.assertRaisesRegex(ValueError,'overlap'):review_spec(path,split)
            spec=self.spec();spec['entries'][0]['ranges']=[[3,5],[4,7]];path.write_text(json.dumps(spec))
            with self.assertRaisesRegex(ValueError,'disjoint'):review_spec(path,split)

    def test_exact_batch_quota_and_rng_resume(self):
        demos=[('demo',i) for i in range(10)];corrections=[('correction',i) for i in range(3)]
        rng=np.random.default_rng(42);state=copy.deepcopy(rng.bit_generator.state)
        chosen,counts=sample_bc(demos,corrections,64,.25,rng)
        self.assertEqual(counts,dict(demo=48,correction=16))
        self.assertEqual(sum(r[0]=='correction' for r in chosen),16)
        other=np.random.default_rng();other.bit_generator.state=state
        self.assertEqual(chosen,sample_bc(demos,corrections,64,.25,other)[0])
        for fraction in (1.,float('nan'),-.1):
            with self.assertRaises(ValueError):sample_bc(demos,corrections,64,fraction,rng)
        with self.assertRaises(ValueError):sample_bc(demos,[],64,.25,rng)


if __name__=='__main__':
    unittest.main()
