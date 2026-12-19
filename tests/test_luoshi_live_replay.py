import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from luoshi_env.episodes import file_hash
from luoshi_env.live_replay import VisualReplayLoader, CommitWatcher
from luoshi_env.reward_inference import load_acceptance


class LiveReplayTests(unittest.TestCase):
    def test_user_acceptance_pins_unchanged_failed_validation(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); checkpoint=root/'ckpt';checkpoint.mkdir()
            for name in ('state.msgpack','metadata.json'):(checkpoint/name).write_text('fixture')
            dataset=root/'dataset.json';dataset.write_text('{}')
            doc=dict(schema='luoshi-visual-reward-acceptance-v1',status='not_ready',task='insertion_only',
                comparison='>',threshold=.85,checkpoint=str(checkpoint),
                checkpoint_sha256=file_hash(checkpoint/'state.msgpack'),metadata_sha256=file_hash(checkpoint/'metadata.json'),
                dataset_path=str(dataset),dataset_sha256=file_hash(dataset),contract_sha256='task',episodes={'one':{'false_first_trigger':True}})
            source=root/'validation.json';source.write_text(json.dumps(doc))
            with self.assertRaises(ValueError):load_acceptance(source)
            approved=copy.deepcopy(doc);approved['status']='operator_accepted'
            approved['operator_decision']=dict(use_visual_rewards=True,reason='Explicit user decision',validation_path=str(source),validation_sha256=file_hash(source))
            path=root/'operator.json';path.write_text(json.dumps(approved))
            self.assertEqual(load_acceptance(path)['status'],'operator_accepted')
            approved['episodes']['one']['false_first_trigger']=False;path.write_text(json.dumps(approved))
            with self.assertRaises(ValueError):load_acceptance(path)
            self.assertEqual(json.loads(source.read_text())['status'],'not_ready')

    def test_watcher_waits_for_report_deduplicates_and_protects_holdout(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'commits').mkdir();episode=root/'new'/'episode';episode.mkdir(parents=True)
            for eid in ('new','heldout'):
                (root/'commits'/(eid+'.json')).write_text(json.dumps(dict(episode_path=str(episode))))
            calls=[]
            service=SimpleNamespace(identity={},request=lambda kind,payload:(calls.append(payload) or dict(success=True)))
            watcher=CommitWatcher(root,service,seen={'heldout'})
            watcher.scan();self.assertEqual(calls,[])
            (episode.parent/'report.json').write_text('{}')
            watcher.scan();watcher.scan()
            self.assertEqual([c['entry']['episode_id'] for c in calls],['new'])

    def test_visual_prefix_is_causal_and_original_rewards_are_unchanged(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);buffers=root/'replay';(buffers/'commits').mkdir(parents=True)
            directory=root/'run'/'episode';directory.mkdir(parents=True)
            task={'images':{'wrist_left':{}},'action_shape':[6]}
            session=dict(purpose='task',task_objective='insertion_only',backend='live',mode='online',contract=task)
            (directory/'session.json').write_text(json.dumps(session));(directory.parent/'report.json').write_text('{"status":"passed"}')
            marker=buffers/'commits'/'episode.json';marker.write_text(json.dumps(dict(episode_path=str(directory),final=dict(outcome='success'))))
            rows=[dict(observations={'wrist_left':np.zeros((1,128,128,3),np.uint8)},next_observations={'wrist_left':np.zeros((1,128,128,3),np.uint8)},rewards=0.,actions=np.zeros(6),masks=1.,dones=False,infos=dict(step=i,episode_id='episode',action_source='human',takeover_id=1)) for i in range(4)]
            model=SimpleNamespace(task=task,keys=['wrist_left'],info={'checkpoint_sha256':'classifier'},
                probabilities=lambda images:np.array([.01,.1,.9,.95,.95]+[.95]*27))
            loader=VisualReplayLoader(buffers,root/'derived',model,{'status':'operator_accepted'},1,['wrist_left'])
            entry=dict(episode_id='episode',commit_sha256=file_hash(marker))
            with patch('luoshi_env.live_replay.verify_episode_commit',return_value=({},dict(buffer=rows))),patch('luoshi_env.live_replay.read_steps',return_value=[]):
                result=loader(entry)
                self.assertEqual(len(result),2)
                self.assertEqual([r['rewards'] for r in result],[0.,1.])
                self.assertTrue(result[-1]['dones'])
                self.assertEqual([r['rewards'] for r in rows],[0.,0.,0.,0.])
                report=directory.parent/'report.json';report.write_text('{"status":"failed"}')
                with self.assertRaises(ValueError):loader(entry)
