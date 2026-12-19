import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from luoshi_env.human_insertion_reward import prepare_human_manifest, load_human_manifest
from luoshi_env.insertion_task import project_prefix


class HumanRewardTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.buffers = self.root/'replay'
        self.labels = self.root/'labels'
        (self.buffers/'commits').mkdir(parents=True)
        self.labels.mkdir()
        for eid, positive in [('positive', True), ('negative', False)]:
            run = self.root/eid
            (run/'episode').mkdir(parents=True)
            session = run/'episode/session.json'
            session.write_text(json.dumps(dict(episode_id=eid, mode='online', contract={'images': {'wrist_left': {}}})))
            (run/'report.json').write_text(json.dumps(dict(status='passed')))
            for step in (0,4): (run/'episode'/f'step-{step:06d}.npz').write_bytes(b'fixture')
            marker=self.buffers/'commits'/(eid+'.json')
            marker.write_text(json.dumps(dict(episode_id=eid, schema='luoshi-hil-v2',backend='live',mode='online',
                contract_sha256='contract',episode_path=str(run/'episode'),session_sha256=hashlib.sha256(session.read_bytes()).hexdigest(),
                final=dict(steps=5,outcome='success' if positive else 'failure'),raw_steps_sha256={})))
            annotation=dict(schema='luoshi-visual-stage-labels-v1',episode_id=eid,run=str(run),
                commit_sha256=hashlib.sha256(marker.read_bytes()).hexdigest(),inserted_intervals_complete=True,
                no_insertions=not positive,ranges=[dict(start=3,end=5,label='inserted')] if positive else [])
            (self.labels/(eid+'.json')).write_text(json.dumps(annotation))

    def test_causal_terminal_rewards_and_unchanged_rows(self):
        manifest=prepare_human_manifest(self.labels,self.buffers,self.root/'derived')
        rows=[dict(infos={},rewards=0.,masks=1.,dones=False) for _ in range(5)]
        original=copy.deepcopy(rows)
        success=project_prefix(rows,manifest['episodes']['positive'])
        self.assertEqual(len(success),3)  # observation 3 is next_obs of transition 2
        self.assertEqual([r['rewards'] for r in success],[0.,0.,1.])
        self.assertEqual(success[-1]['masks'],0.)
        failure=project_prefix(rows,manifest['episodes']['negative'])
        self.assertEqual(len(failure),5)
        self.assertEqual(sum(r['rewards'] for r in failure),0.)
        self.assertTrue(failure[-1]['dones'])
        self.assertEqual(rows,original)

    def test_reject_altered_prefix_or_annotation(self):
        output=self.root/'derived'
        document=prepare_human_manifest(self.labels,self.buffers,output)
        document['episodes']['positive']['stop_exclusive']=2
        (output/'prefixes.json').write_text(json.dumps(document))
        with self.assertRaises(ValueError): load_human_manifest(output/'prefixes.json',self.buffers)
        (output/'annotations/positive.json').write_text('{}')
        with self.assertRaises(ValueError): load_human_manifest(output/'prefixes.json',self.buffers)

    def test_reject_incomplete_labels(self):
        path=self.labels/'positive.json';data=json.loads(path.read_text());data['inserted_intervals_complete']=False
        path.write_text(json.dumps(data))
        with self.assertRaises(ValueError): prepare_human_manifest(self.labels,self.buffers,self.root/'derived')

    def test_cli_requires_offline_and_rejects_service(self):
        cmd=[sys.executable,'scripts/luoshi_train_sac.py','--bc-checkpoint','unused','--audit','unused',
             '--buffers','unused','--output','unused','--insertion-manifest','unused','--reward-source','human-annotations']
        for extras, message in [([], 'require --experimental-offline'),(['--experimental-offline','--serve'],'cannot run an Actor-Learner')]:
            result=subprocess.run(cmd+extras,capture_output=True,text=True)
            self.assertNotEqual(result.returncode,0)
            self.assertIn(message,result.stderr)


if __name__=='__main__': unittest.main()
