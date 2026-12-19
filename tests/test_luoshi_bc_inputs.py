"""Train/test isolation and deployment-equivalent BC preprocessing."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from luoshi_env.model_inputs import fit_inputs, transform_observation, InputAgent, state_indices, VisualHistory, history_records
from luoshi_env.learning import frozen_split, load_dataset


class BCInputTests(unittest.TestCase):
    def test_history_shares_pixels_and_preserves_nonmatching_next_observation(self):
        rows=[]
        for step in range(12):
            obs=dict(state=np.full((1,23),step,np.float32),
                     image=np.full((1,8,8,3),step,np.uint8))
            nxt=dict(state=np.full((1,23),step+1,np.float32),
                     image=np.full((1,8,8,3),99 if step==5 else step+1,np.uint8))
            rows.append(dict(observations=obs,next_observations=nxt,
                             infos=dict(episode_id='a',step=step)))
        actual=history_records(rows,8,('image',))
        online=VisualHistory(8,('image',))
        for source,row in zip(rows,actual):
            expected=online.append(source['observations'])
            np.testing.assert_array_equal(row['observations']['image'],expected['image'])
            np.testing.assert_array_equal(row['next_observations']['image'],
                np.concatenate([expected['image'][1:],source['next_observations']['image']],axis=0))
        self.assertTrue(np.shares_memory(actual[4]['observations']['image'],
                                         actual[5]['observations']['image']))
        self.assertFalse(actual[0]['observations']['image'].flags.writeable)
        self.assertEqual(rows[5]['next_observations']['image'][0,0,0,0],99)

    def test_temporal_augmentation_does_not_invent_motion(self):
        import jax
        from flax.core import freeze
        from luoshi_env.model_inputs import history_augmentation
        pattern=np.arange(8*8*3,dtype=np.uint8).reshape(1,1,8,8,3)
        images=np.tile(pattern,(2,8,1,1,1))
        batch=freeze({'observations':{'image':images},'next_observations':{'image':images}})
        result=history_augmentation(('image',))(batch,jax.random.PRNGKey(4))
        for key in result:
            values=np.asarray(result[key]['image'])
            for t in range(8):np.testing.assert_array_equal(values[:,0],values[:,t])

    def test_visual_history_is_causal_episode_local_and_current_state_only(self):
        rows=[]
        for eid in ['a','b']:
            for step in range(3):
                obs=dict(state=np.full((1,23),step,np.float32),image=np.full((1,8,8,3),step,np.uint8))
                nxt=dict(state=np.full((1,23),step+1,np.float32),image=np.full((1,8,8,3),step+1,np.uint8))
                rows.append(dict(observations=obs,next_observations=nxt,infos=dict(episode_id=eid,step=step)))
        actual=history_records(rows,3,('image',))
        for offset in (0,3):
            online=VisualHistory(3,('image',))
            for step in range(3):
                value=online.append(rows[offset+step]['observations'])
                np.testing.assert_array_equal(value['image'],actual[offset+step]['observations']['image'])
                self.assertEqual(value['state'].shape,(1,23))
                np.testing.assert_array_equal(actual[offset+step]['next_observations']['image'][-1],step+1)
            np.testing.assert_array_equal(actual[offset]['observations']['image'],0)
        np.testing.assert_array_equal(actual[1]['observations']['image'][:,0,0,0],[0,0,1])
        with self.assertRaisesRegex(ValueError,'discontinuous'):history_records([rows[0],rows[2]],3,('image',))

    def test_policy_observation_advances_across_human_and_hold(self):
        from luoshi_env.policies import CheckpointPolicy
        policy=object.__new__(CheckpointPolicy);policy.history_length=3;policy.task={'images':{'image':{}},'action_shape':[6]}
        policy.history=VisualHistory(3,('image',));policy.last_raw=policy.current_observation=None
        seen=[];policy.agent=SimpleNamespace(sample_actions=lambda obs,**kw:seen.append(obs) or np.zeros(6))
        for i in range(5):
            obs=dict(state=np.zeros((1,23),np.float32),image=np.full((1,8,8,3),i,np.uint8))
            policy.observe(obs)  # Also called on steps that do not invoke the policy.
        policy.propose(obs)
        np.testing.assert_array_equal(seen[0]['image'][:,0,0,0],[2,3,4])
        self.assertEqual(len(policy.history.frames),3)

    def rows(self):
        return [dict(observations=dict(state=np.arange(46,dtype=np.float32)[None]+i,
                                       image=np.full((1,8,8,3),i,np.uint8))) for i in range(3)]

    def test_dual_arm_selection_and_velocity_invariance(self):
        rows=self.rows();cfg=fit_inputs(rows,'no-dq')
        self.assertEqual(len(cfg['state_indices']),32)
        obs=rows[1]['observations'];before=transform_observation(obs,cfg,('image',))
        changed=dict(obs,state=obs['state'].copy());changed['state'][:,7:14]+=500;changed['state'][:,30:37]-=500
        after=transform_observation(changed,cfg,('image',))
        np.testing.assert_array_equal(before['state'],after['state'])
        self.assertEqual(obs['state'].shape,(1,46))
        self.assertTrue(np.isfinite(before['state']).all())

    def test_batched_and_single_deployment_transform_match(self):
        rows=self.rows();cfg=fit_inputs(rows,'no-dq')
        batch={k:np.stack([r['observations'][k] for r in rows]) for k in rows[0]['observations']}
        batched=transform_observation(batch,cfg,('image',))
        for i,row in enumerate(rows):
            single=transform_observation(row['observations'],cfg,('image',))
            for key in single:np.testing.assert_array_equal(single[key],batched[key][i])

    def test_no_vision_and_statistics_fit_only_given_training_rows(self):
        rows=self.rows();cfg=fit_inputs(rows,'full','none')
        np.testing.assert_array_equal(cfg['mean'],np.arange(46)+1)
        self.assertEqual(cfg['fitted_transitions'],3)
        out=transform_observation(rows[2]['observations'],cfg,('image',))
        self.assertFalse(out['image'].any());self.assertTrue(rows[2]['observations']['image'].any())
        cfg['scale'][0]=0
        with self.assertRaises(ValueError):transform_observation(rows[0]['observations'],cfg,('image',))

    def test_agent_inference_uses_same_input_boundary(self):
        cfg=fit_inputs(self.rows(),'no-dq');seen=[]
        agent=SimpleNamespace(sample_actions=lambda obs,**kw:seen.append(obs) or np.zeros(12))
        InputAgent(agent,cfg,('image',)).sample_actions(self.rows()[0]['observations'],argmax=True)
        self.assertEqual(seen[0]['state'].shape,(1,32))

    def test_split_rejects_overlap_and_train_loader_never_loads_test(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'commits').mkdir()
            from luoshi_env.episodes import file_hash
            for eid in ['train','val','test']:
                (root/'commits'/f'{eid}.json').write_text(json.dumps(dict(episode_id=eid)))
            spec=dict(schema='luoshi-learning-split-v1',training_episode_ids=['train'],validation_episode_ids=['val'],
                test_episode_ids=['test'],commit_sha256={eid:file_hash(root/'commits'/f'{eid}.json') for eid in ['train','val','test']})
            path=root/'split.json';path.write_text(json.dumps(spec));args=SimpleNamespace(split=path,resume=None,buffers=root,allow_synthetic=True)
            loaded=frozen_split(args)
            with patch('luoshi_env.learning.read_buffers',return_value={}) as read:
                manifests,_,_=load_dataset(args,loaded)
            self.assertEqual(read.call_args.kwargs['episode_ids'],{'train','val'})
            self.assertEqual({m['episode_id'] for m in manifests},{'train','val'})
            spec['test_episode_ids']=['val'];path.write_text(json.dumps(spec))
            with self.assertRaisesRegex(ValueError,'overlap'):frozen_split(args)
            spec['test_episode_ids']=['test'];path.write_text(json.dumps(spec))
            (root/'commits/test.json').write_text('{}')
            with self.assertRaisesRegex(ValueError,'changed'):load_dataset(args,spec)


if __name__=='__main__':
    unittest.main()
