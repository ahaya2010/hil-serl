"""Configuration, multi-arm ownership and learned-policy contracts; no devices."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

from luoshi_env.cartesian_control import InputArbiter
from luoshi_env.episodes import digest, validate_receipt
from luoshi_env.policies import CheckpointPolicy, load_policy
from luoshi_env.session_config import load, deployment, contract, spaces
from luoshi_env.tool_io import WristGripper

ROOT=Path(__file__).resolve().parents[1]


class CommonSessionTests(unittest.TestCase):
    def test_v5_single_wrist_contract_is_separate_from_v4(self):
        config = load(ROOT/'configs/luoshi_session/insertion-v5.example.json')
        arms, cameras = deployment(config, 'synthetic')
        task = contract(config, 'synthetic', arms, cameras)
        self.assertEqual(set(task['images']), {'wrist_left'})
        self.assertEqual(task['task_objective'], 'insertion_only')
        self.assertEqual(task['images']['wrist_left']['preprocess']['crop_xyxy'], [240, 70, 432, 262])
        old = load(ROOT/'configs/luoshi_session/insertion-v4.example.json')
        old_arms, old_cameras = deployment(old, 'synthetic')
        old_task = contract(old, 'synthetic', old_arms, old_cameras)
        self.assertNotIn('task_objective', old_task)
        self.assertNotEqual(digest(task), digest(old_task))

    def config(self):
        return load(ROOT/'configs/luoshi_session/insertion.example.json')

    def task(self):
        config=self.config()
        arms,cameras=deployment(config,'synthetic')
        return contract(config,'synthetic',arms,cameras)

    def test_common_contract_has_actual_names_and_no_legacy_diagnostic_flags(self):
        task=self.task()
        self.assertEqual(task['arm_order'],['left'])
        self.assertEqual(set(task['images']),{'wrist_left','scene'})
        self.assertEqual(task,json.loads(json.dumps(task)))
        for token in ('user_authorized','pipeline_visual_input','task_training_eligible','d405_physical_mount','right_wrist'):
            self.assertNotIn(token,json.dumps(task))

    def test_arm_order_controls_model_dimensions_and_checkpoint_identity(self):
        config=self.config()
        config['arm_order'].append('right')
        config['arms']['right']=dict(host_env='TEST_OTHER_ARM',local_env='TEST_LOCAL')
        arms,cameras=deployment(config,'synthetic')
        task=contract(config,'synthetic',arms,cameras)
        obs,action=spaces(task)
        self.assertEqual(action.shape,(12,))
        self.assertEqual(obs['state'].shape,(1,46))
        config['arm_order'].reverse()
        self.assertNotEqual(digest(task),digest(contract(config,'synthetic',arms,cameras)))

    def test_multiarms_policy_takeover_cancels_every_unselected_action(self):
        arbiter=InputArbiter('online',arm_order=['left','right'])
        mouse=dict(axes=[0.]*6,motion_ns=100_000_000_000)
        proposal=np.linspace(-.4,.4,12)
        action,_=arbiter.select(mouse,['p'],100_000_000_000,proposal,dict(kind='bc',version='test'))
        np.testing.assert_array_equal(action,proposal)
        mouse['axes'][0]=.5
        action,meta=arbiter.select(mouse,[],100_000_000_000,proposal)
        self.assertEqual((meta['source'],meta['takeover_id']),('human',1))
        np.testing.assert_array_equal(action[6:],0)
        mouse['axes']=[0.]*6
        arbiter.select(mouse,['2'],100_000_000_000)
        mouse['axes'][0]=.5
        action,meta=arbiter.select(mouse,['t'],100_000_000_000)
        self.assertEqual(meta['selected_arm'],'right')
        np.testing.assert_array_equal(action[:6],0)
        self.assertGreater(action[6],0)

    def test_checkpoint_required_and_mismatch_never_falls_back_to_hold(self):
        with self.assertRaises(ValueError):
            load_policy('checkpoint',None,self.task())
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory)/'metadata.json').write_text(json.dumps(dict(contract_sha256='wrong')))
            with self.assertRaisesRegex(ValueError,'contract differ'):
                load_policy('checkpoint',directory,self.task())

    def test_model_action_outside_normalized_contract_is_not_silently_clipped(self):
        policy=object.__new__(CheckpointPolicy)
        policy.task=self.task()
        policy.agent=SimpleNamespace(sample_actions=lambda *a,**k:np.full(6,1.1))
        with self.assertRaises(ValueError):
            policy.propose({})

    def test_per_arm_receipt_swapping_is_detected(self):
        start,end=1_000_000_000,1_050_000_000
        command=dict(sequence=0,epoch=0,source='human',action=[.1]*6+[.2]*6,
            accepted_sequence=0,accepted=True,sent_to_robot=False,arm_order=['left','right'],arms={})
        def row(t):
            return dict(host_received_monotonic_ns=t,host_available_monotonic_ns=t+100,
                        parent_received_monotonic_ns=t+200)
        previous=dict(cutoff_monotonic_ns=start,robots={a:row(start-1_000_000) for a in command['arm_order']},cameras={})
        following=dict(cutoff_monotonic_ns=end,robots={a:row(end-1_000_000) for a in command['arm_order']},cameras={})
        for index,arm in enumerate(command['arm_order']):
            receipt=dict(sequence=0,epoch=0,source='human',action=command['action'][index*6:(index+1)*6],
                         sent_monotonic_ns=start+1_000_000,dispatched_monotonic_ns=start+2_000_000)
            command['arms'][arm]=receipt
            following['robots'][arm]['applied']=copy.deepcopy(receipt)
        validate_receipt(previous,following,command,np.array(command['action']),'synthetic')
        command['arms']['left'],command['arms']['right']=command['arms']['right'],command['arms']['left']
        with self.assertRaises(ValueError):
            validate_receipt(previous,following,command,np.array(command['action']),'synthetic')

    def test_gripper_reuses_provided_handle_and_does_not_fabricate_force(self):
        calls=[]
        class Values:
            def __init__(self,values):self.values=values
            def content(self):return self.values
        class Robot:
            def XPRWModbusRTUReg(self,unit,fn,address,kind,count,data,crc,ec):
                calls.append((fn,address))
                if address==0x0200:data.values=[1,2,321]
                if address==0x0402:data.values=[0]
                ec['ec']=0
        tool=WristGripper(SimpleNamespace(PyTypeVectorInt=Values),Robot(),dict(unit=1,force_percent=20))
        self.assertEqual(tool.read_state()['position'],321)
        request=tool.set_target(0)
        self.assertEqual(request['target'],0)
        self.assertEqual(calls[-2:],[(6,0x0101),(6,0x0103)])
        self.assertNotIn('force',tool.read_state())
        calls.clear()
        tool.config.pop('force_percent')
        tool.set_target(1000)
        self.assertEqual([c for c in calls if c[0]==6],[(6,0x0103)])


if __name__=='__main__':
    unittest.main()
