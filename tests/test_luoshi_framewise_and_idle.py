import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np

from luoshi_env.framewise_evaluation import evaluate_frames
from luoshi_env.idle_training_view import propose_edges, static_state
from luoshi_env.training_ranges import apply_ranges, apply_label_ranges, load_ranges, INTERVAL_SCHEMA
from luoshi_env.episodes import file_hash


class FramewiseTests(unittest.TestCase):
    def test_bc_checkpoint_sidecar_has_actor_only_and_original_indices(self):
        from luoshi_env.framewise_evaluation import record_checkpoint_metrics
        class Model:
            def sample_actions(self, observations, argmax):
                return np.ones((len(observations['state']),6))
        rows=[dict(actions=np.zeros(6), observations=dict(state=np.zeros((1,23))),
                   infos=dict(episode_id='demo',step=i+5),dones=i==2) for i in range(3)]
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);cp=root/'cp';cp.mkdir()
            (cp/'metadata.json').write_text(json.dumps(dict(model={'kind':'bc'})))
            (cp/'state.msgpack').write_bytes(b'fixture')
            report=record_checkpoint_metrics(Model(),rows,cp,root/'curves')
            self.assertEqual(report['frames'],3)
            self.assertEqual(set(report['metrics']),{'actor_mse'})
            self.assertEqual(report['metrics']['actor_mse']['mean'],1)
            self.assertIn('demo,5,False', (root/'curves/frames.csv').read_text())

    def test_all_frames_and_target_params_are_distinct(self):
        from luoshi_env.framewise_evaluation import predict
        class Distribution:
            def mode(self):return np.zeros((3,6))
        class Core:
            state=SimpleNamespace(params=2, target_params=5)
            def forward_critic(self, observations, actions, rng, grad_params, train):
                self_outer.assertFalse(train)
                return grad_params*np.stack([actions[:,2],actions[:,2]])
            def forward_policy(self, observations, train):return Distribution()
        self_outer=self
        actual=predict.__wrapped__(Core(),{},np.zeros((3,6)),np.tile([0,0,-1,0,0,0],(3,1)))
        np.testing.assert_array_equal(actual[1],-2)
        np.testing.assert_array_equal(actual[3],-5)
        rows=[dict(actions=np.full(6,i),observations={'state':np.array([i]),'wrist_left':np.zeros((1,2,2,3),np.uint8)}) for i in range(5)]
        def fake(core,obs,a,b):
            q=np.stack([a[:,0],a[:,0]])
            return q,q-1,q+3,q+1,a+2
        with patch('luoshi_env.framewise_evaluation.predict',fake), patch('luoshi_env.framewise_evaluation.transform_observation',lambda obs,*args:obs):
            values=evaluate_frames(SimpleNamespace(agent=None,image_keys=['wrist_left'],inputs={}),rows,[0,0,-1,0,0,0],batch_size=3)
        self.assertEqual(values['online_demo'].shape,(2,5))
        np.testing.assert_array_equal(values['online_gap'],1)
        np.testing.assert_array_equal(values['target_gap'],2)
        np.testing.assert_array_equal(values['actor_mse'],4)


class IdleViewTests(unittest.TestCase):
    def test_only_edges_and_context(self):
        a=np.zeros((200,6));a[65]=.2;a[120]=.2
        start,stop=propose_edges(a,np.arange(200)*50_000_000)
        self.assertLessEqual(start,45);self.assertGreaterEqual(stop,141)
        self.assertLess(start,65);self.assertGreater(stop,120)
        self.assertEqual(propose_edges(np.zeros((200,6)),np.arange(200)*50_000_000),(0,200))

    def test_static_feedback_and_tail_projection_preserve_original(self):
        rows=[dict(infos=dict(episode_id='e',step=i),observations=dict(state=np.zeros((1,23))),
                   rewards=float(i==9),dones=i==9,masks=float(i!=9)) for i in range(10)]
        self.assertTrue(static_state(rows))
        rows[0]['observations']['state'][0,14]=.001
        self.assertFalse(static_state(rows))
        spec=dict(episodes={'e':dict(start_step=2,stop_exclusive=7,terminal_projection='confirmed_inserted_static_tail')})
        result=apply_ranges(rows,spec)
        self.assertEqual([r['infos']['step'] for r in result],list(range(2,7)))
        self.assertEqual(sum(r['rewards'] for r in result),1)
        self.assertTrue(result[-1]['dones']);self.assertEqual(result[-1]['masks'],0)
        self.assertEqual(result[-1]['infos']['training_original_terminal_step'],9)
        self.assertFalse(rows[6]['dones']);self.assertEqual(rows[6]['rewards'],0)
        self.assertEqual(apply_label_ranges('e',[dict(start=4,end=10,label='inserted')],spec),[dict(start=4,end=7,label='inserted')])
        prefix=rows[:5];prefix[-1]=dict(prefix[-1],dones=True,rewards=1,masks=0)
        self.assertEqual(apply_ranges(prefix,spec)[-1]['infos']['step'],4)

    def test_force_and_failure_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'commits').mkdir();(root/'run').mkdir()
            marker=root/'commits/e.json'
            m=dict(mode='online',episode_path=str(root/'run/episode'),final=dict(steps=10,outcome='success'))
            marker.write_text(json.dumps(m))
            entry=dict(start_step=0,stop_exclusive=7,commit_sha256=file_hash(marker),terminal_projection='confirmed_inserted_static_tail')
            spec=dict(schema=INTERVAL_SCHEMA,episodes={'e':entry})
            self.assertEqual(load_ranges(root,spec),spec)
            (root/'run/force_telemetry').mkdir()
            with self.assertRaisesRegex(ValueError,'Force'):load_ranges(root,spec)
            (root/'run/force_telemetry').rmdir()
            m['final']['outcome']='failure';marker.write_text(json.dumps(m));entry['commit_sha256']=file_hash(marker)
            with self.assertRaisesRegex(ValueError,'Invalid'):load_ranges(root,spec)


if __name__=='__main__':unittest.main()
