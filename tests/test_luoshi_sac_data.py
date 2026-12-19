"""Regression checks for frozen data splits, balanced sampling and reward order."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'serl_robot_infra'))
from luoshi_env.sac_data import make_split, sample
from luoshi_env.visual_reward import CycleRewardGate,validate_ranges


class TrainingTests(unittest.TestCase):
    def test_episode_split_and_hash(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);(root/'commits').mkdir();hashes={}
            for eid in ['d0','d1','d2',*('o'+str(i) for i in range(8))]:
                data=json.dumps({'id':eid}).encode();(root/'commits'/(eid+'.json')).write_bytes(data)
                hashes[eid]=hashlib.sha256(data).hexdigest()
            old=dict(training_episode_ids=['d0'],validation_episode_ids=['d1'],test_episode_ids=['d2'],
                     commit_sha256={k:hashes[k] for k in ['d0','d1','d2']})
            meta=dict(training_data=dict(frozen_split=old))
            audit=dict(status='completed',results=[dict(eligible=True,episode_id='o'+str(i),
                outcome='success' if i<6 else 'failure',commit_sha256=hashes['o'+str(i)]) for i in range(8)])
            split=make_split(audit,meta,root)
            self.assertFalse(set(split['online_train'])&set(split['online_validation']))
            self.assertEqual(set(split['online_train']+split['online_validation']),{'o'+str(i) for i in range(8)})
            self.assertEqual(split['demo_test'],['d2'])
            (root/'commits/o0.json').write_text('changed')
            with self.assertRaises(ValueError):make_split(audit,meta,root)
    def test_sampling_is_explicit(self):
        rows=sample(dict(human=['h'],online=['p'],validation=['NEVER']),16,np.random.default_rng(0))
        self.assertEqual(rows.count('h'),8);self.assertEqual(rows.count('p'),8)
        with self.assertRaises(ValueError):sample(dict(human=['h'],online=['p']),3,np.random.default_rng(0))
    def test_gate_cannot_reward_initial_clear(self):
        gate=CycleRewardGate(consecutive=3)
        self.assertEqual(sum(gate.update(0.) for _ in range(20)),0)
        for p in [.99,.99,.5,.99,.99]:self.assertEqual(gate.update(p),0)
        self.assertFalse(gate.inserted_seen)
        self.assertEqual(gate.update(.99),0);self.assertTrue(gate.inserted_seen)
        self.assertEqual(sum(gate.update(.01) for _ in range(10)),1)
        self.assertEqual(gate.update(.99),0)
        with self.assertRaises(ValueError):gate.update(float('nan'))
    def test_annotation_bounds(self):
        validate_ranges([dict(start=0,end=3,label='clear'),dict(start=3,end=5,label='inserted')],6)
        for ranges in [[dict(start=0,end=7,label='clear')],
                       [dict(start=0,end=3,label='clear'),dict(start=2,end=4,label='inserted')]]:
            with self.assertRaises(ValueError):validate_ranges(ranges,6)

if __name__=='__main__':unittest.main()
