"""Single-arm takeover, dispatch safety and crash-resilient buffer routing."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from luoshi_env.right_control import RightArbiter, VelocityPlayer, axes_action, LINEAR_SPEED, ANGULAR_SPEED
from luoshi_env.right_pipeline import (SCHEMA, contract, digest, episode_rows, export_episode,
                                      read_buffers, check_buffer_contract, verify_episode_commit,
                                      buffer_counts)
from usb_insertion.recording import EpisodeWriter


class Clock:
    value = 100.

    def __call__(self):
        return self.value


class Command:
    def __init__(self):
        self.finished = False
        self.pos = np.eye(4).ravel().tolist()

    def setFinished(self):
        self.finished = True


class ControlTests(unittest.TestCase):
    def mouse(self, values=None):
        return dict(axes=[0.]*6 if values is None else values,motion_ns=100_000_000_000)

    def test_latched_takeover_and_chunk_invalidation(self):
        c = RightArbiter('online')
        _, p = c.select(self.mouse(),['p'],100_000_000_000)
        action,h = c.select(self.mouse([.2,0,0,0,0,0]),[],100_000_000_000)
        self.assertEqual((h['source'],h['takeover_id']),('human',1))
        self.assertGreater(action[0],0)
        _,still = c.select(self.mouse(),[],100_000_000_000)
        self.assertEqual(still['source'],'human')
        _,again = c.select(self.mouse(),['p'],100_000_000_000)
        self.assertGreater(again['policy_chunk_id'],p['policy_chunk_id'])
        self.assertEqual(again['policy_chunk_point'],0)
        self.assertGreater(again['epoch'],h['epoch'])

    def test_takeover_wins_handback_and_demo_cannot_enter_policy(self):
        for mode in ('demo','online'):
            c = RightArbiter(mode)
            _,row = c.select(self.mouse(),['p','t'],100_000_000_000)
            self.assertEqual(row['source'],'human')
        _,row = RightArbiter('demo').select(self.mouse(),['p'],100_000_000_000)
        self.assertEqual(row['source'],'human')

    def test_stale_mouse_holds_and_space_cancels(self):
        c = RightArbiter('online')
        action,row = c.select(self.mouse([.2]*6),[],101_000_000_000)
        np.testing.assert_array_equal(action,0)
        self.assertTrue(row['input_recovery_hold'])
        c = RightArbiter('online')
        action,row = c.select(self.mouse([.2]*6),[' '],100_000_000_000)
        np.testing.assert_array_equal(action,0)
        self.assertEqual(row['source'],'hold')
        action,row = c.select(self.mouse([.2]*6),[],100_000_000_000)
        np.testing.assert_array_equal(action,0)
        self.assertEqual(row['source'],'hold')
        action,row = c.select(self.mouse([.2]*6),['t'],100_000_000_000)
        self.assertEqual(row['source'],'human')

    def test_demo_manual_pause_remains_human_attributed_and_latched(self):
        c=RightArbiter('demo')
        for keys in ([' '],[],['p']):
            action,row=c.select(self.mouse([.2]*6),keys,100_000_000_000)
            np.testing.assert_array_equal(action,0)
            self.assertEqual(row['source'],'human')
        action,row=c.select(self.mouse([.2]*6),['t'],100_000_000_000)
        self.assertTrue(np.any(action))

    def player(self, home=None):
        clock,command = Clock(),Command()
        home = np.eye(4) if home is None else home
        command.pos = home.ravel().tolist()
        player = VelocityPlayer(home,np.array([[1.,0,0],[0,0,1],[0,-1,0]]),command,clock)
        player.callback()
        return player,clock,command

    def message(self,sequence=0,epoch=0,action=None):
        return dict(sequence=sequence,epoch=epoch,source='human',sent_monotonic_ns=100_000_000_000,
                    action=[0,.5,0,0,0,0] if action is None else action)

    def test_first_dispatch_right_world_mapping_and_epoch_rebase(self):
        p,c,command = self.player()
        p.submit(self.message(),np.eye(4))
        c.value += .001
        p.callback()
        self.assertAlmostEqual(p.target[2,3],-.00005)
        self.assertEqual(p.applied['sequence'],0)
        p.submit(self.message(1,1,[0.]*6),np.eye(4))
        c.value += .001
        p.callback()
        np.testing.assert_array_equal(p.target,np.eye(4))

    def test_pending_dispatch_cannot_be_overwritten(self):
        p,_,_ = self.player()
        p.submit(self.message(),np.eye(4))
        with self.assertRaises(RuntimeError):
            p.submit(self.message(1),np.eye(4))

    def test_callback_gap_stops_without_catchup(self):
        p,c,command = self.player()
        p.submit(self.message(),np.eye(4))
        c.value += .021
        p.callback()
        self.assertTrue(command.finished)
        self.assertFalse(p.running)
        np.testing.assert_array_equal(p.target,np.eye(4))

    def test_feedback_watchdog_and_stale_command_rejected(self):
        p,c,command = self.player()
        c.value += p.settings['INPUT_TIMEOUT'] + .01
        with self.assertRaises(ValueError):
            p.submit(self.message(),np.eye(4))
        p.last_tick=c.value-.001
        p.heartbeat=c.value
        p.callback()
        self.assertIn('watchdog',p.error)

    def test_envelope_rejects_target_instead_of_clipping(self):
        p,c,command = self.player()
        measured=np.eye(4)
        measured[0,3]=p.settings['MAX_TRANSLATION_M']+.01
        p.submit(self.message(action=[1.,0,0,0,0,0]),measured)
        c.value += .001
        p.callback()
        self.assertIn('envelope',p.error)
        np.testing.assert_array_equal(p.target,np.eye(4))

    def test_world_rotation_is_left_multiplied_in_base_coordinates(self):
        from scipy.spatial.transform import Rotation
        home=np.eye(4)
        home[:3,:3]=Rotation.from_euler('y',.4).as_matrix()
        p,c,_=self.player(home)
        action=[0,0,0,.2,.3,.4]
        p.submit(self.message(action=action),home)
        c.value+=.001
        p.callback()
        expected=Rotation.from_rotvec(p.world_to_base@np.array(action[3:])*ANGULAR_SPEED*.001).as_matrix()@home[:3,:3]
        np.testing.assert_allclose(p.target[:3,:3],expected,atol=1e-12)

    def test_nonzero_hold_and_source_change_without_epoch_rejected(self):
        p,c,_=self.player()
        message=self.message()
        message['source']='hold'
        with self.assertRaises(ValueError):
            p.submit(message,np.eye(4))
        p.submit(self.message(),np.eye(4))
        c.value+=.001
        p.callback()
        message=self.message(1)
        message['source']='policy'
        with self.assertRaises(ValueError):
            p.submit(message,np.eye(4))


class StorageTests(unittest.TestCase):
    def make_episode(self, root, mode='online', outcome='success', identifier='ep', interrupted=False):
        task=contract('synthetic',dict(right_wrist='fake-d405',scene='fake-zed'))
        session=dict(schema=SCHEMA,episode_id=identifier,contract=task,contract_sha256=digest(task),
                     backend='synthetic',mode=mode,input_origin='scripted_fixture')
        writer=EpisodeWriter(root/identifier,session)
        def aligned(ns):
            row=dict(host_received_monotonic_ns=ns-2_000_000,
                     host_available_monotonic_ns=ns-1_500_000,parent_received_monotonic_ns=ns-1_000_000)
            return dict(cutoff_monotonic_ns=ns,robot=row,cameras=dict(right_wrist=row,scene=row))
        def obs(i):
            return dict(state=np.zeros((1,23),np.float32),
                        wrist=np.full((1,128,128,3),i,np.uint8),scene=np.full((1,128,128,3),i+10,np.uint8))
        for i in range(4):
            source='human' if mode=='demo' or i in (1,3) else 'policy'
            command=dict(sequence=i,accepted_sequence=i,accepted=True,action=[0.]*6,
                sent_to_robot=False,source=source,epoch=i,takeover_id=i if source=='human' and mode=='online' else 0,
                sent_monotonic_ns=1_000_000_000+i*50_000_000+2_000_000,
                dispatched_monotonic_ns=1_000_000_000+i*50_000_000+3_000_000,
                policy_kind='zero_hold_stub',policy_version='hold-v1')
            arrays={**{'obs_'+k:v for k,v in obs(i).items()},**{'next_'+k:v for k,v in obs(i+1).items()},'action':np.zeros(6,np.float32)}
            writer.append(arrays,dict(observation_timing=aligned(1_000_000_000+i*50_000_000),
                timing=aligned(1_000_000_000+(i+1)*50_000_000),command=command))
        if not interrupted:
            writer.finish(outcome,'test_fixture')
        return root/identifier

    def test_full_demo_and_intervention_stores_are_distinct(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for mode in ('demo','online'):
                export_episode(self.make_episode(root,mode=mode,identifier=mode),root/'replay')
            data=read_buffers(root/'replay',allow_diagnostic=True)
            self.assertEqual({k:len(v) for k,v in data.items()},dict(buffer=8,demo_buffer=4,intervention_buffer=2))
            self.assertTrue(all(r['dones'] for r in data['intervention_buffer']))
            np.testing.assert_array_equal(data['intervention_buffer'][0]['next_observations']['wrist'],2)
            with self.assertRaises(ValueError):
                read_buffers(root/'replay')

    def test_abort_and_interrupted_episode_bootstrap_without_false_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for missing in (False,True):
                episode=self.make_episode(root,outcome='aborted',identifier=str(missing),interrupted=missing)
                _,_,rows=episode_rows(episode)
                self.assertTrue(rows[-1]['dones'])
                self.assertTrue(rows[-1]['infos']['truncated'])
                self.assertEqual((rows[-1]['masks'],rows[-1]['rewards']),(1.,0.))

    def test_failure_demo_not_seeded_and_hash_corruption_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            ep=self.make_episode(root,mode='demo',outcome='failure')
            export_episode(ep,root/'replay')
            data=read_buffers(root/'replay',allow_diagnostic=True)
            self.assertEqual(len(data['demo_buffer']),0)
            self.assertEqual(data['buffer'][-1]['masks'],0.)
            path=next((root/'replay/buffer').glob('*.pkl'))
            path.write_bytes(path.read_bytes()+b'corrupt')
            with self.assertRaises(ValueError):
                read_buffers(root/'replay',allow_diagnostic=True)

    def test_duplicate_export_refused_and_uncommitted_files_not_loaded(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            ep=self.make_episode(root)
            export_episode(ep,root/'replay')
            with self.assertRaises(ValueError):
                export_episode(ep,root/'replay')
            (root/'replay/buffer/orphan.pkl').write_bytes(b'not a pickle')
            self.assertEqual(len(read_buffers(root/'replay',allow_diagnostic=True)['buffer']),4)

    def test_crash_before_commit_marker_can_be_retried(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            ep=self.make_episode(root)
            with patch('luoshi_env.episodes.atomic_json',side_effect=OSError('simulated power loss')):
                with self.assertRaises(OSError):
                    export_episode(ep,root/'replay')
            self.assertEqual(len(read_buffers(root/'replay',allow_diagnostic=True)['buffer']),0)
            export_episode(ep,root/'replay')
            self.assertEqual(len(read_buffers(root/'replay',allow_diagnostic=True)['buffer']),4)

    def test_verification_rejects_wrong_buffers_and_changed_raw_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ep = self.make_episode(root)
            other = self.make_episode(root, identifier='other')
            export_episode(other, root/'replay')
            with self.assertRaisesRegex(ValueError, 'not committed'):
                verify_episode_commit(ep, root/'replay', allow_diagnostic=True)
            export_episode(ep, root/'replay')
            _, data = verify_episode_commit(ep, root/'replay', allow_diagnostic=True)
            self.assertEqual(len(data['buffer']), 4)
            with patch('luoshi_env.episodes.pickle.load', side_effect=AssertionError('Image reload')):
                self.assertEqual(buffer_counts(root/'replay')['buffer'], 8)
            (ep/'episode.json').write_text(json.dumps(dict(steps=4, outcome='failure', reason='tampered')))
            with self.assertRaisesRegex(ValueError, 'committed evidence'):
                verify_episode_commit(ep, root/'replay', allow_diagnostic=True)


if __name__=='__main__':
    unittest.main()
