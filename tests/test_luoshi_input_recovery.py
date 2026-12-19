"""Deterministic dropout, recovery and RT watchdog checks; no hardware."""
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from luoshi_env.input_recovery import InputRecovery
from luoshi_env.cartesian_control import InputArbiter, VelocityPlayer

N = 100_000_000_000

class RecoveryTests(unittest.TestCase):
    def test_deadline_and_fresh_neutral_required(self):
        g = InputRecovery(.25)
        self.assertFalse(g.update(True,N,N+250_000_000)['waiting'])
        self.assertTrue(g.update(True,N,N+251_000_000)['waiting'])
        # Fresh nonzero packets must not release or extend the deadline.
        self.assertTrue(g.update(True,N+1_000_000_000,N+1_000_000_000)['waiting'])
        self.assertTrue(g.update(False,N,N+2_000_000_000,neutral_ns=N)['waiting'])
        with self.assertRaisesRegex(RuntimeError,'8 seconds'):
            g.update(True,N+8_250_000_000,N+8_250_000_000)

    def test_neutral_releases_but_idle_neutral_never_times_out(self):
        g = InputRecovery(.25)
        self.assertFalse(g.update(False,0,N)['waiting'])
        g.update(True,N,N+251_000_000)
        self.assertFalse(g.update(False,N+1_000_000_000,N+1_000_000_000,
                                  neutral_ns=N+1_000_000_000)['waiting'])
        self.assertFalse(g.update(False,N+1_000_000_000,N+30_000_000_000)['waiting'])

    def test_stale_neutral_and_future_timestamps_do_not_unlock(self):
        g = InputRecovery(.25)
        g.update(True,N,N+251_000_000)
        self.assertTrue(g.update(False,N+300_000_000,N+1_000_000_000,
                                 neutral_ns=N+300_000_000)['waiting'])
        with self.assertRaisesRegex(RuntimeError,'Future'):
            g.update(False,N+2_000_000_000,N+1_000_000_000)

    def test_arbiter_blocks_handback_and_reuses_takeover_id(self):
        a = InputArbiter('online',arm_order=['left','right'])
        neutral = dict(axes=[0.]*6,motion_ns=N)
        a.select(neutral,['p'],N)
        moving = dict(axes=[.5,0,0,0,0,0],motion_ns=N)
        _, c = a.select(moving,[],N)
        self.assertEqual(c['takeover_id'],1)
        for keys in (['p'],['t'],['2'],['r']):
            act,c = a.select(moving,keys,N+300_000_000)
            np.testing.assert_array_equal(act,0)
            self.assertEqual(c['source'],'hold')
            self.assertEqual(c['selected_arm'],'left')
        neutral['motion_ns'] = N+500_000_000
        act,c = a.select(neutral,['p'],N+500_000_000)
        self.assertEqual(c['source'],'human')
        self.assertEqual(c['takeover_id'],1)
        moving['motion_ns'] = N+550_000_000
        act,c = a.select(moving,[],N+550_000_000)
        self.assertGreater(act[0],0)
        self.assertEqual(c['takeover_id'],1)

    def test_rt_event_is_visible_even_after_new_nonzero_report(self):
        a = InputArbiter('demo')
        act,c = a.select(dict(axes=[.3]*6,motion_ns=N+300_000_000,
            input_recovery=dict(started_ns=N+250_000_000)), [], N+300_000_000)
        self.assertEqual(c['source'],'hold')
        np.testing.assert_array_equal(act,0)

    def player(self):
        clock = SimpleNamespace(value=N/1e9)
        command = SimpleNamespace(setFinished=lambda:None)
        p = VelocityPlayer(np.eye(4),np.eye(3),command,clock=lambda:clock.value)
        p.callback()
        return p,clock

    def tick(self,p,clock,sequence,ns,motion_ns,axes,source='human',neutral_ns=0):
        clock.value=ns/1e9
        p.last_tick=clock.value-.001
        p.heartbeat=p.feedback_time=clock.value
        p.submit(dict(sequence=sequence,epoch=0,source=source,action=axes,
            input_axes=axes,input_motion_ns=motion_ns,input_neutral_ns=neutral_ns,
            input_recovery=dict(p.input_recovery_state),
            sent_monotonic_ns=ns),p.target)
        p.callback()

    def test_rt_holds_before_parent_notices_and_nonzero_cannot_resume(self):
        p,c = self.player()
        self.tick(p,c,0,N+1_000_000,N,[.5,0,0,0,0,0])
        before=p.target.copy()
        self.tick(p,c,1,N+251_000_000,N,[.5,0,0,0,0,0])
        np.testing.assert_array_equal(before,p.target)
        self.assertIsNone(p.error)
        self.assertTrue(p.applied['input_recovery_interrupted'])
        self.tick(p,c,2,N+300_000_000,N+300_000_000,[.5,0,0,0,0,0])
        np.testing.assert_array_equal(before,p.target)
        self.tick(p,c,3,N+400_000_000,N+400_000_000,[0.]*6,neutral_ns=N+400_000_000)
        self.tick(p,c,4,N+450_000_000,N+450_000_000,[.5,0,0,0,0,0],neutral_ns=N+400_000_000)
        self.assertGreater(p.target[0,3],before[0,3])

    def test_rt_stops_after_eight_seconds_with_fresh_commands_and_feedback(self):
        p,c = self.player()
        self.tick(p,c,0,N+251_000_000,N,[.5,0,0,0,0,0])
        self.tick(p,c,1,N+8_250_000_000,N,[.5,0,0,0,0,0])
        self.assertIn('8 seconds',p.error)
        self.assertFalse(p.running)

    def test_rt_interrupts_an_already_dispatched_command(self):
        p,c = self.player()
        self.tick(p,c,0,N+240_000_000,N,[.5,0,0,0,0,0])
        before=p.target.copy()
        dispatched=p.applied['dispatched_monotonic_ns']
        c.value=(N+251_000_000)/1e9
        p.last_tick=c.value-.001
        p.callback()
        self.assertIsNone(p.error)
        np.testing.assert_array_equal(p.target,before)
        self.assertTrue(p.applied['input_recovery_interrupted'])
        self.assertEqual(p.applied['dispatched_monotonic_ns'],dispatched)

    def test_communication_watchdog_still_250_ms(self):
        p,c=self.player()
        c.value += .251
        p.last_tick = c.value-.001
        p.callback()
        self.assertIn('watchdog',p.error)
        self.assertEqual(p.settings['INPUT_TIMEOUT'],.25)

    def test_rt_does_not_resume_queued_policy_before_parent_acknowledges_dropout(self):
        p,c = self.player()
        self.tick(p,c,0,N+251_000_000,N,[.5,0,0,0,0,0])
        before=p.target.copy()
        ns=N+300_000_000
        c.value=ns/1e9
        p.last_tick=c.value-.001
        p.heartbeat=p.feedback_time=c.value
        p.submit(dict(sequence=1,epoch=1,source='policy',action=[.5]*6,
            input_axes=[0.]*6,input_motion_ns=ns,input_neutral_ns=ns,
            sent_monotonic_ns=ns),p.target)
        p.callback()
        self.assertIsNone(p.error)
        self.assertFalse(p.input_recovery_state['waiting'])
        np.testing.assert_array_equal(p.target,before)
        self.assertTrue(p.applied['input_recovery_interrupted'])

    def test_synthetic_demo_preserves_episode_and_filters_hold_samples(self):
        from luoshi_env.episodes import episode_rows, read_buffers
        from luoshi_env.session import record
        from luoshi_env.session_config import ROOT, load
        from luoshi_env.model_inputs import actionable_records, history_records
        stale = {}
        def fixture(step, mode, ending):
            now=time.monotonic_ns()
            if step==2:
                stale['ns']=now-300_000_000
            if 2<=step<=8:
                return [],dict(axes=[.3,0,0,0,0,0],motion_ns=stale['ns'])
            return (['y'] if step==12 else []),dict(axes=([0.]*6 if step==9 else [.3,0,0,0,0,0]),motion_ns=now)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            args=SimpleNamespace(backend='synthetic',mode='demo',policy='none',checkpoint=None,
                buffers=root/'replay',output=root/'run',scripted=True,mouse_path=None,
                seconds=15,ending='success',sdk_root=ROOT/'unused-sdk')
            config=load(ROOT/'configs/luoshi_session/insertion-v5.example.json')
            with patch('luoshi_env.session.fixture',fixture):
                self.assertEqual(record(args,config),0)
            _,final,rows=episode_rows(root/'run/episode')
            self.assertEqual(final['outcome'],'success')
            holds=[r for r in rows if r['infos'].get('input_recovery_hold')]
            self.assertGreaterEqual(len(holds),7)
            for row in holds:
                np.testing.assert_array_equal(row['actions'],0)
                self.assertEqual(row['infos']['action_source'],'hold')
            data=read_buffers(root/'replay',allow_diagnostic=True)
            self.assertEqual(len(data['demo_buffer']),12)
            self.assertFalse(data['intervention_buffer'])
            train=actionable_records(history_records(data['demo_buffer'],8,['wrist_left']))
            self.assertEqual(len(train),12-len(holds))
            self.assertEqual(train[-1]['rewards'],1)

if __name__=='__main__':
    unittest.main()
