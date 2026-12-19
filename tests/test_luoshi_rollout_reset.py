"""Post-trial resets never alter task replay, metrics or failure labels."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from luoshi_env.rollout_reset import record_with_reset


class RolloutResetTests(unittest.TestCase):
    def config(self):
        return dict(task_objective='insertion_only', arm_order=['left'])

    def args(self, root):
        return SimpleNamespace(output=root/'online-one', mode='online', policy='checkpoint',
            checkpoint=root/'model', buffers=root/'replay', reward_acceptance=None,
            evaluation=True, purpose='task', reset_seconds=15, seconds=120,
            allow_experimental_policy=True, policy_sampling='stochastic', policy_seed=42)

    def run_case(self, key='y', outcome='success', status='passed', code=0,
                 approved=True, clean=True, committed=True, reset_reason='automatic_retreat_complete', fixed=False):
        calls, prompts = [], []
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            args = self.args(root)
            def recorder(a, config):
                calls.append(deepcopy(a))
                a.output.mkdir(parents=True)
                reset = a.purpose == 'reset'
                r = dict(status='passed' if reset else status,
                         outcome='unlabelled' if reset else outcome,
                         termination_key=None if reset else key,
                         termination_reason=reset_reason if reset else 'operator_'+outcome,
                         export_committed=False if reset else committed,
                         children={'robot:left':dict(cleanup_confirmed=clean)})
                (a.output/'report.json').write_text(json.dumps(r))
                if not reset:
                    (a.output/'trial-metrics.json').write_text('original metrics')
                return 0 if reset else code
            def confirm():
                prompts.append(True)
                return approved
            config=self.config()
            if fixed:
                config['arms']={'left':{'manual_reset_pose_path':'test-only.json'}}
            result = record_with_reset(args, config, recorder=recorder, confirm=confirm)
            summary = json.loads((args.output/'post-trial-reset.json').read_text())
            self.assertEqual((args.output/'trial-metrics.json').read_text(), 'original metrics')
            self.assertEqual(json.loads((args.output/'report.json').read_text())['outcome'], outcome)
            if len(calls)==2:
                reset = calls[1]
                self.assertEqual(reset.output, args.output.parent/'resets'/('reset-'+args.output.name))
                self.assertIsNone(reset.buffers)
                self.assertIsNone(reset.checkpoint)
                self.assertIsNone(reset.reward_acceptance)
                self.assertFalse(reset.evaluation)
                self.assertFalse(reset.allow_experimental_policy)
                self.assertFalse(reset.reset_after_trial)
                self.assertTrue(reset.auto_start and reset.auto_retreat)
                self.assertEqual((reset.policy,reset.policy_sampling),('hold','deterministic'))
                self.assertEqual(reset.seconds,15)
            return result, calls, prompts, summary

    def test_success_y_resets_once_without_prompt_or_next_task(self):
        code,calls,prompts,summary=self.run_case()
        self.assertEqual(code,0)
        self.assertEqual(len(calls),2)
        self.assertFalse(prompts)
        self.assertEqual(summary['status'],'completed')

    def test_fixed_target_changes_confirmed_r_but_not_successful_y(self):
        _, calls, _, summary=self.run_case(key='f',outcome='failure',fixed=True)
        self.assertTrue(calls[1].fixed_return)
        self.assertEqual(summary['reset_kind'],'fixed_pose')
        _, calls, _, summary=self.run_case(fixed=True)
        self.assertFalse(calls[1].fixed_return)
        self.assertEqual(summary['reset_kind'],'retreat_then_horizontal')

    def test_failure_and_truncation_require_confirmation(self):
        for key,outcome in [('f','failure'),('x','aborted')]:
            for approved in (False,True):
                with self.subTest(key=key,approved=approved):
                    code,calls,prompts,s=self.run_case(key=key,outcome=outcome,approved=approved)
                    self.assertEqual(code,0)
                    self.assertEqual(len(prompts),1)
                    self.assertEqual(len(calls),2 if approved else 1)
                    self.assertEqual(s['status'],'completed' if approved else 'skipped_by_operator')

    def test_q_timeout_or_visual_success_do_not_reset(self):
        for key,outcome in [('q','aborted'),(None,'unlabelled'),(None,'success')]:
            code,calls,prompts,s=self.run_case(key=key,outcome=outcome)
            self.assertEqual(code,0)
            self.assertEqual(len(calls),1)
            self.assertFalse(prompts)

    def test_failed_cleanup_export_or_record_does_not_reset_even_after_y(self):
        for kwargs in [dict(status='failed',code=1),dict(clean=False),dict(committed=False),dict(code=1)]:
            code,calls,prompts,s=self.run_case(**kwargs)
            self.assertNotEqual(code,0)
            self.assertEqual(len(calls),1)
            self.assertFalse(prompts)

    def test_cancelled_reset_does_not_retry(self):
        code,calls,_,s=self.run_case(reset_reason='automatic_retreat_cancelled')
        self.assertNotEqual(code,0)
        self.assertEqual(len(calls),2)
        self.assertEqual(s['status'],'reset_incomplete')

    def test_invalid_config_rejected_before_recording(self):
        with tempfile.TemporaryDirectory() as folder:
            args=self.args(Path(folder))
            for config in [dict(task_objective='insertion_only',arm_order=['left','right']),
                           dict(task_objective='insert_extract',arm_order=['left'])]:
                with self.assertRaises(ValueError):
                    record_with_reset(args,config,recorder=lambda *a:self.fail('should not connect'))

    def test_synthetic_task_then_measured_reset_preserves_task_and_buffer(self):
        from luoshi_env.session import record
        from luoshi_env.session_config import ROOT, load
        class Policy:
            info=dict(kind='bc',version='synthetic-reset-fixture')
            def observe(self,obs): pass
            def propose(self,obs): return np.zeros(6,np.float32)
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            args=self.args(root)
            args.backend='synthetic';args.scripted=True;args.mouse_path=None
            args.sdk_root=ROOT/'unused-sdk';args.ending='success';args.seconds=10
            args.compress_raw=False
            config=load(ROOT/'configs/luoshi_session/insertion-v5.example.json')
            from scipy.spatial.transform import Rotation
            goal_rotation=Rotation.from_euler('y', .2).as_matrix()
            taught=root/'orientation.json'
            taught.write_text(json.dumps(dict(schema='luoshi-reset-orientation-v1', arm='left',
                tcp_rotation_in_base=goal_rotation.tolist(), flange_T_tcp=np.eye(4).tolist())))
            config['arms']['left']['reset_orientation_path']=str(taught)
            fixed=root/'fixed.json'
            fixed_goal=np.eye(4);fixed_goal[:3,3]=[.45,.03,.33]
            fixed.write_text(json.dumps(dict(schema='luoshi-reset-pose-v1',arm='left',
                tcp_in_base=fixed_goal.tolist(),flange_T_tcp=np.eye(4).tolist())))
            config['arms']['left']['manual_reset_pose_path']=str(fixed)
            original={}
            def recorder(a,c):
                if a.purpose=='reset':
                    original['report']=(args.output/'report.json').read_bytes()
                    original['metrics']=(args.output/'trial-metrics.json').read_bytes()
                return record(a,c,policy=Policy() if a.purpose=='task' else None)
            self.assertEqual(record_with_reset(args,config,recorder=recorder),0)
            self.assertEqual((args.output/'report.json').read_bytes(),original['report'])
            self.assertEqual((args.output/'trial-metrics.json').read_bytes(),original['metrics'])
            summary=json.loads((args.output/'post-trial-reset.json').read_text())
            result=summary['reset_result']
            self.assertEqual(result['termination_reason'],'automatic_retreat_complete')
            self.assertFalse(result['export_committed'])
            self.assertEqual(result['purpose'],'reset')
            self.assertEqual(len(list((args.buffers/'commits').glob('*.json'))),1)
            reset=Path(summary['reset_run'])
            self.assertFalse((reset/'trial-metrics.json').exists())
            plan=result['automatic_retreat_plan']
            self.assertAlmostEqual(np.linalg.norm(np.asarray(plan['goal_base'])-np.asarray(plan['start_tcp'])[:3,3]),.05)
            np.testing.assert_allclose(result['automatic_orientation_plan']['goal_rotation'], goal_rotation)
            self.assertIsNone(result['manual_fixed_pose_reset'])


if __name__=='__main__':
    unittest.main()
