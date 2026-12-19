"""Taught pose return geometry, measured completion, cancellation and y isolation."""
import copy
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from luoshi_env.fixed_pose_reset import FixedPoseReturn, translation_plan, fixed_orientation_plan
from luoshi_env.retreat import SessionArbiter, retreat_plan
import test_luoshi_retreat


class FixedPoseResetTests(unittest.TestCase):
    def test_independent_recording_saves_measured_result_without_replay(self):
        from luoshi_env.session import record
        from luoshi_env.session_config import ROOT, load
        def operator(step, mode, ending):
            return {2:['r'], 90:['q']}.get(step, []), dict(axes=[0.]*6,motion_ns=time.monotonic_ns())
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            goal=np.eye(4);goal[:3,3]=[.41,.01,.3]
            goal[:3,:3]=Rotation.from_euler('y',.05).as_matrix()
            target=root/'target.json'
            target.write_text(json.dumps(dict(schema='luoshi-reset-pose-v1',arm='left',
                tcp_in_base=goal.tolist(),flange_T_tcp=np.eye(4).tolist())))
            config=load(ROOT/'configs/luoshi_session/insertion-v5.example.json')
            config['arms']['left']['manual_reset_pose_path']=str(target)
            args=SimpleNamespace(backend='synthetic',mode='online',policy='hold',checkpoint=None,
                buffers=None,output=root/'run',scripted=True,mouse_path=None,seconds=15,
                ending='success',sdk_root=ROOT/'unused-sdk',purpose='reset')
            with patch('luoshi_env.session.fixture',operator):
                self.assertEqual(record(args,config),0)
            report=json.loads((args.output/'report.json').read_text())
            self.assertFalse(report['export_committed'])
            self.assertFalse((args.output/'replay').exists())
            result=report['manual_fixed_pose_reset']
            self.assertEqual(result['status'],'completed')
            self.assertLess(result['position_error_m'],1e-8)
            np.testing.assert_allclose(result['actual_tcp'],goal,atol=1e-8)
            args.output=root/'confirmed-r'
            args.auto_start=args.auto_retreat=args.fixed_return=True
            self.assertEqual(record(args,config),0)
            report=json.loads((args.output/'report.json').read_text())
            self.assertEqual(report['termination_reason'],'fixed_pose_reset_complete')
            self.assertFalse(report['export_committed'])
            self.assertEqual(report['confirmed_fixed_pose_reset']['status'],'completed')
            np.testing.assert_allclose(report['confirmed_fixed_pose_reset']['actual_tcp'],goal,atol=1e-8)
            args.output=root/'success-three-cm'
            args.fixed_return=False
            config['success_reset']=dict(kind='withdraw_then_fixed',withdraw_distance_m=.03)
            self.assertEqual(record(args,config),0)
            report=json.loads((args.output/'report.json').read_text())
            self.assertFalse(report['export_committed'])
            self.assertEqual(report['termination_reason'],'fixed_pose_reset_complete')
            plan=report['automatic_retreat_plan']
            self.assertAlmostEqual(np.linalg.norm(np.asarray(plan['goal_base'])-np.asarray(plan['start_tcp'])[:3,3]),.03)
            self.assertEqual(report['automatic_fixed_translation_plan']['kind'],'fixed_translation')
            np.testing.assert_allclose(report['confirmed_fixed_pose_reset']['actual_tcp'],goal,atol=1e-8)

    def test_success_reset_withdraws_three_cm_before_fixed_return(self):
        from luoshi_env.continuous_collection import WithdrawThenFixedReturn, ResetCancelled
        settings, row, player, clock, goal = self.fixture()
        settings['RETREAT_DISTANCE_M'] = .03
        controller = WithdrawThenFixedReturn({'left':dict(settings=settings)})
        arbiter = SessionArbiter('online', {'left':dict(settings=settings)})
        start = np.asarray(row['tcp']).copy()
        phases = []
        complete = False
        for tick in range(1, 8001):
            clock.value = 100 + tick*.001
            player.heartbeat = player.feedback_time = clock.value
            if (tick-1) % 50 == 0:
                ns=round(clock.value*1e9)
                mouse=dict(axes=[0.]*6,motion_ns=ns)
                events, complete = controller.update(mouse,[],ns,{'left':row})
                if events:
                    phases.append(controller.active_plan.get('kind','withdraw'))
                if complete:
                    break
                action, control=arbiter.select(mouse,events,ns,{'left':row},reset_plan=controller.active_plan)
                player.submit(dict(control,action=action.tolist(),sequence=(tick-1)//50,
                                   sent_monotonic_ns=ns),row['tcp'])
            player.callback()
            self.assertIsNone(player.error)
            row['tcp']=row['target_tcp']=player.target.tolist()
            if not controller.withdrawal_complete:
                np.testing.assert_allclose(player.target[:3,:3], start[:3,:3], atol=1e-10)
        self.assertTrue(complete)
        self.assertEqual(phases[-2:], ['fixed_translation','fixed_orientation'])
        self.assertEqual(len(phases),3)
        self.assertAlmostEqual(np.linalg.norm(np.array(controller.withdrawal.plan['goal_base'])-start[:3,3]),.03)
        np.testing.assert_allclose(player.target,goal,atol=1e-10)
        self.assertEqual(controller.controller.result['status'],'completed')
        interrupted=WithdrawThenFixedReturn({'left':dict(settings=settings)})
        with self.assertRaises(ResetCancelled):
            interrupted.update(mouse,['q'],ns,{'left':row})

    def fixture(self, frame='world'):
        settings, _, row, player, clock = test_luoshi_retreat.RetreatTests().fixture(frame)
        row['dq'] = [0.]*7
        goal = np.asarray(row['tcp']).copy()
        goal[:3, 3] += [.03, -.04, .02]
        goal[:3, :3] = Rotation.from_rotvec([.3, -.2, .1]).as_matrix() @ goal[:3, :3]
        settings['MANUAL_RESET_TARGET'] = dict(tcp_in_base=goal.tolist(), flange_T_tcp=row['flange_T_tcp'])
        return settings, row, player, clock, goal

    def test_fixed_return_reaches_same_pose_in_all_control_frames(self):
        for frame in ('world', 'base', 'tool'):
            with self.subTest(frame=frame):
                settings, row, player, clock, goal = self.fixture(frame)
                arbiter = SessionArbiter('online', {'left':dict(settings=settings)})
                for tick in range(1, 5001):
                    clock.value = 100 + tick*.001
                    player.heartbeat = player.feedback_time = clock.value
                    if (tick-1) % 50 == 0:
                        ns=round(clock.value*1e9)
                        mouse=dict(axes=[0.]*6,motion_ns=ns)
                        action, control=arbiter.select(mouse,['r'] if tick == 1 else [],ns,{'left':row})
                        player.submit(dict(control, action=action.tolist(), sequence=(tick-1)//50,
                                           sent_monotonic_ns=ns),row['tcp'])
                    player.callback()
                    self.assertIsNone(player.error)
                    row['tcp']=row['target_tcp']=player.target.tolist()
                self.assertEqual(arbiter.last_fixed_reset['status'],'completed')
                np.testing.assert_allclose(player.target, goal, atol=1e-10)
                # A second r from the same goal must not drift by another retreat distance.
                action, control=arbiter.select(mouse,['r'],ns+1_000_000_000,{'left':row})
                np.testing.assert_allclose(arbiter.fixed_reset.plan['goal_base'],goal[:3,3])
                np.testing.assert_allclose(action,0,atol=1e-10)

    def test_commanded_arrival_without_measured_arrival_never_completes(self):
        settings, row, _, _, goal=self.fixture()
        controller=FixedPoseReturn(row,settings)
        initial=np.array(row['tcp'])
        commanded=initial.copy();commanded[:3,3]=goal[:3,3]
        row['target_tcp']=commanded.tolist()
        self.assertEqual(controller.update(row,1_000_000_000),'waiting')
        self.assertEqual(controller.update(row,2_000_000_000),'waiting')
        actual=commanded.copy();actual[0,3]+=.00011
        row['tcp']=actual.tolist()
        controller.update(row,3_000_000_000)
        self.assertEqual(controller.update(row,4_000_000_000),'waiting')
        actual[0,3]-=.00011;row['tcp']=actual.tolist()
        controller.update(row,5_000_000_000)
        self.assertEqual(controller.update(row,5_500_000_000),'next')
        row['target_tcp']=goal.tolist()
        self.assertEqual(controller.update(row,6_500_000_000),'waiting')
        row['tcp']=goal.tolist()
        controller.update(row,7_000_000_000)
        self.assertEqual(controller.update(row,7_500_000_000),'completed')

    def test_translation_accepts_newer_rt_anchor_but_checks_final_orientation(self):
        settings, row, _, _, goal = self.fixture()
        controller = FixedPoseReturn(row, settings)
        start = np.asarray(row['tcp'])
        arrived = start.copy()
        arrived[:3, 3] = goal[:3, 3]
        # Actual incident: RT anchor differs by 2.58e-6 rad from planner sample.
        arrived[:3, :3] = Rotation.from_rotvec([2.6e-6, 0, 0]).as_matrix() @ start[:3, :3]
        row['tcp'] = row['target_tcp'] = arrived.tolist()
        self.assertEqual(controller.update(row, 1_000_000_000), 'waiting')
        self.assertEqual(controller.update(row, 1_500_000_000), 'next')
        self.assertEqual(controller.update(row, 2_500_000_000), 'waiting')
        row['tcp'] = row['target_tcp'] = goal.tolist()
        controller.update(row, 3_000_000_000)
        self.assertEqual(controller.update(row, 3_500_000_000), 'completed')

    def test_translation_rejects_rotation_outside_existing_tolerance(self):
        settings, row, _, _, goal = self.fixture()
        controller = FixedPoseReturn(row, settings)
        arrived = np.asarray(row['tcp'])
        arrived[:3, 3] = goal[:3, 3]
        arrived[:3, :3] = Rotation.from_rotvec([.002, 0, 0]).as_matrix() @ arrived[:3, :3]
        row['tcp'] = row['target_tcp'] = arrived.tolist()
        controller.update(row, 1_000_000_000)
        self.assertEqual(controller.update(row, 2_000_000_000), 'waiting')

    def test_rotation_keeps_exact_taught_xyz_not_feedback_residual(self):
        settings,row,_,_,goal=self.fixture()
        measured=np.asarray(row['tcp']); measured[:3,3]=goal[:3,3]+[.00005,0,0]
        row['tcp']=measured.tolist()
        plan=fixed_orientation_plan(row,settings)
        np.testing.assert_array_equal(np.asarray(plan['start_tcp'])[:3,3],goal[:3,3])
        np.testing.assert_array_equal(plan['goal_base'],goal[:3,3])

    def test_y_auto_retreat_override_does_not_use_manual_target(self):
        settings,row,_,_,_=self.fixture()
        arbiter=SessionArbiter('online',{'left':dict(settings=settings)})
        expected=retreat_plan(row,settings)
        _,control=arbiter.select(dict(axes=[0.]*6,motion_ns=100_000_000_000),['r'],
                                 100_000_000_000,{'left':row},reset_plan=expected)
        self.assertIsNone(arbiter.fixed_reset)
        self.assertIsNone(arbiter.last_fixed_reset)
        np.testing.assert_allclose(control['retreat']['goal_base'],expected['goal_base'])

    def test_space_and_mouse_cancel_fixed_return_without_success(self):
        for keys, axes in [([' '],[0.]*6),([],[.5,0,0,0,0,0])]:
            settings,row,_,_,_=self.fixture()
            arbiter=SessionArbiter('online',{'left':dict(settings=settings)})
            now=100_000_000_000
            arbiter.select(dict(axes=[0.]*6,motion_ns=now),['r'],now,{'left':row})
            action,control=arbiter.select(dict(axes=axes,motion_ns=now+50_000_000),keys,now+50_000_000,{'left':row})
            self.assertEqual(arbiter.last_fixed_reset['status'],'cancelled')
            self.assertNotIn('retreat',control)
            np.testing.assert_array_equal(action,0)

    def test_reference_envelope_and_target_integrity_still_checked(self):
        settings,row,player,clock,_=self.fixture()
        plan=translation_plan(row,settings)
        message=dict(source='human',sequence=0,epoch=1,retreat=plan,action=plan['action'],
                     sent_monotonic_ns=round(clock.value*1e9))
        bad=copy.deepcopy(message);bad['retreat']['goal_base'][0]+=.001
        with self.assertRaisesRegex(ValueError,'goal/action'):
            player.submit(bad,row['tcp'])
        player.settings=dict(settings,MAX_TRANSLATION_M=.01)
        with self.assertRaisesRegex(ValueError,'envelope'):
            player.submit(message,row['tcp'])


if __name__ == '__main__':
    unittest.main()
