"""Insertion task boundaries, non-destructive views and real lifecycle fixtures."""
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from luoshi_env.insertion_task import annotated_prefix, project_prefix, extend_split, filter_split, load_manifest
from luoshi_env.reward_inference import load_acceptance, sequence_metrics
from luoshi_env.episodes import export_episode, read_buffers

ROOT = Path(__file__).resolve().parents[1]


class FakeReward:
    """Deterministic probability fixture, deliberately not a loadable checkpoint."""
    info = dict(checkpoint_sha256='fixture', threshold=.85)
    warmup_ms = 0

    def __init__(self):
        self.count = 0

    def probability(self, obs):
        self.count += 1
        return .99 if self.count >= 4 else .1


class NeverReward(FakeReward):
    def probability(self, obs):
        return .1


class InsertionTests(unittest.TestCase):
    def test_observation_boundary_and_nonmutating_rewards(self):
        entry = annotated_prefix(dict(ranges=[dict(start=3,end=5,label='inserted')]), 6)
        rows = [dict(observations={'x':i}, next_observations={'x':i+1}, actions=i,
                     rewards=float(i==5), dones=i==5, masks=float(i!=5),
                     infos=dict(step=i, outcome='success' if i==5 else None)) for i in range(6)]
        before = copy.deepcopy(rows)
        prefix = project_prefix(rows, entry)
        self.assertEqual(len(prefix), 3)
        self.assertEqual(prefix[-1]['next_observations']['x'], 3)
        self.assertEqual([r['rewards'] for r in prefix], [0,0,1])
        self.assertEqual([r['masks'] for r in prefix], [1,1,0])
        self.assertEqual(rows, before)
        self.assertFalse(annotated_prefix(dict(ranges=[dict(start=0,end=2,label='inserted')]),6)['eligible'])
        self.assertFalse(annotated_prefix(dict(ranges=[]),6)['eligible'])
        negative = annotated_prefix(dict(ranges=[], inserted_intervals_complete=True, no_insertions=True), 6)
        self.assertEqual(sum(r['rewards'] for r in project_prefix(rows, negative)), 0)

    def test_split_preserves_evaluation_when_new_round_arrives(self):
        old = dict(demo_train=['d'], demo_validation=['v'], demo_test=['t'], online_train=['a'],
                   online_validation=['b'], commit_sha256={k:k for k in 'dvtab'})
        candidate = dict(old, online_train=['b','c'], online_validation=['a','e'],
                         commit_sha256={k:k for k in 'dvtabce'})
        merged = extend_split(old,candidate)
        self.assertEqual(merged['online_train'], ['a','c'])
        self.assertEqual(merged['online_validation'], ['b','e'])
        candidate['commit_sha256']['a']='changed'
        with self.assertRaises(ValueError):extend_split(old,candidate)
        with self.assertRaises(ValueError):filter_split(old,dict(episodes={}))

    def test_early_false_trigger_and_missing_acceptance_rejected(self):
        metrics=sequence_metrics([.1,.99,.2,.99],[False,False,False,True])
        self.assertTrue(metrics['false_first_trigger'])
        self.assertFalse(metrics['correct_first_trigger'])
        self.assertEqual(metrics['false_positive_frames'],1)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'acceptance.json'
            path.write_text(json.dumps(dict(status='not_ready')))
            with self.assertRaises(ValueError):load_acceptance(path)
            path.write_text(json.dumps(dict(schema='luoshi-insertion-prefix-v1',task='insertion_only',episodes={})))
            with self.assertRaises(ValueError):load_manifest(path,Path(tmp))

    def lifecycle(self, output, purpose, model):
        from luoshi_env.session_config import load, deployment, contract
        from luoshi_env.session import _record
        from luoshi_env.policies import load_policy
        config=load(ROOT/'configs/luoshi_session/insertion.example.json')
        arms,cameras=deployment(config,'synthetic')
        task=contract(config,'synthetic',arms,cameras)
        args=SimpleNamespace(output=output,backend='synthetic',mode='online',scripted=True,
            ending='success',purpose=purpose,seconds=20,buffers=None,mouse_path=None,
            sdk_root=ROOT/'xcore/xcoresdk_python-v0.7.1.ar_6')
        result=_record(args,config,arms,cameras,task,load_policy('hold',None,task),model)
        self.assertEqual(result,0,json.loads((output/'report.json').read_text()))
        return json.loads((output/'report.json').read_text())

    def test_synthetic_visual_termination_and_reset_exclusion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            report=self.lifecycle(root/'insertion','task',FakeReward())
            self.assertEqual(report['steps'],3)
            self.assertEqual(report['termination_reason'],'visual_insertion_probability_gt_0.85')
            rows=read_buffers(root/'insertion/replay',allow_diagnostic=True)['buffer']
            self.assertEqual([r['rewards'] for r in rows],[0,0,1])
            self.assertEqual([r['dones'] for r in rows],[False,False,True])
            from luoshi_env.actor_learner import load_live_episode
            from luoshi_env.episodes import file_hash
            marker=root/'insertion/replay/commits/insertion.json'
            descriptor=dict(episode_id='insertion',commit_sha256=file_hash(marker))
            session=json.loads((root/'insertion/episode/session.json').read_text())
            with self.assertRaises(ValueError):
                load_live_episode(root/'insertion/replay',descriptor,session['contract'],'fixture',8)
            loaded=load_live_episode(root/'insertion/replay',descriptor,session['contract'],'fixture',8,allow_synthetic=True)
            self.assertEqual(len(loaded),3)
            self.assertEqual(loaded[-1]['observations']['scene'].shape,(8,128,128,3))
            self.assertEqual(loaded[-1]['rewards'],1)
            reset=self.lifecycle(root/'reset','reset',None)
            self.assertFalse(reset['export_committed'])
            self.assertFalse((root/'reset/replay').exists())
            with self.assertRaisesRegex(ValueError,'reset'):
                export_episode(root/'reset/episode',root/'must-not-exist')

    def test_manual_success_does_not_fabricate_visual_reward(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'manual-report'
            report=self.lifecycle(root,'task',NeverReward())
            self.assertEqual(report['outcome'],'unlabelled')
            rows=read_buffers(root/'replay',allow_diagnostic=True)['buffer']
            self.assertEqual(sum(r['rewards'] for r in rows),0)
            self.assertEqual(rows[-1]['masks'],1)

    def test_sac_exploration_uses_fresh_reproducible_keys(self):
        from luoshi_env.policies import CheckpointPolicy, load_policy
        policy=object.__new__(CheckpointPolicy)
        policy.task=dict(action_shape=[6])
        policy.sampling='stochastic';policy.sampling_seed=7;policy.sampling_key=None
        keys=[]
        def sample(obs, **kwargs):
            self.assertFalse(kwargs['argmax'])
            keys.append(np.asarray(kwargs['seed']))
            return np.zeros(6)
        policy.agent=SimpleNamespace(sample_actions=sample)
        policy.propose({});policy.propose({})
        self.assertFalse(np.array_equal(keys[0],keys[1]))
        policy.sampling_key=None
        policy.propose({})
        np.testing.assert_array_equal(keys[0],keys[2])
        with self.assertRaises(ValueError):load_policy('hold',None,policy.task,'stochastic')


if __name__ == '__main__':
    unittest.main()
