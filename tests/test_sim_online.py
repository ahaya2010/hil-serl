"""Sampling/update budgets and committed replay provenance, without hardware."""
import copy
import json
from pathlib import Path
import pickle
import tempfile
import unittest

from serl_launcher.utils.sim_online import check_resume, checkpoint_at_barrier, load_chunks, quota
from serl_launcher.utils.offline_training import sha256


class OnlineTests(unittest.TestCase):
    def setUp(self):
        self.config = dict(start_actor_steps=0,start_updates=0,training_starts=1000,
                           actor_steps=10000,learner_iterations=1000)

    def test_warmup_uses_real_transition_count(self):
        self.assertEqual(quota(999,self.config),0)
        self.assertEqual(quota(1000,self.config),0)
        self.assertEqual(quota(5500,self.config),500)
        self.assertEqual(quota(10000,self.config),1000)
        self.assertEqual(quota(11000,self.config),1000)

    def test_resume_earns_only_new_updates(self):
        self.config.update(start_actor_steps=10000,start_updates=1000,
                           actor_steps=10200,learner_iterations=1020)
        self.assertEqual(quota(10000,self.config),1000)
        self.assertEqual(quota(10100,self.config),1010)
        self.assertEqual(quota(10200,self.config),1020)

    def test_resume_rejects_changed_training_semantics_and_cursors(self):
        keys=('seed','demo_sha256','reward_mode','intervention','reset_seed_base',
              'batch_size','capacity','cta_ratio','schema','task_config_sha256')
        config=dict.fromkeys(keys,'unchanged')
        config.update(start_actor_steps=1000,start_updates=10)
        commit=dict(config=copy.deepcopy(config),actor_steps=1000,updates=10)
        check_resume(config,commit)
        for key in keys:
            changed=dict(config,**{key:'changed'})
            with self.assertRaises(ValueError):check_resume(changed,commit)
        with self.assertRaises(ValueError):
            check_resume(dict(config,start_actor_steps=1001),commit)
        for key in ('exp_name', 'encoder_type'):
            with self.assertRaises(ValueError):
                check_resume(dict(config, **{key: 'different'}), commit)

    def test_explicit_scripted_to_human_handoff(self):
        keys = ('seed', 'demo_sha256', 'reward_mode', 'reset_seed_base', 'batch_size',
                'capacity', 'cta_ratio', 'schema', 'task_config_sha256')
        parent = dict.fromkeys(keys, 'same')
        parent.update(intervention='scripted', keyboard_test=False)
        commit = dict(config=parent, actor_steps=10000, updates=1000)
        child = dict(parent, intervention='keyboard', start_actor_steps=10000, start_updates=1000)
        with self.assertRaises(ValueError):
            check_resume(child, commit)
        child['intervention_handoff'] = True
        check_resume(child, commit)
        with self.assertRaises(ValueError):
            check_resume(dict(child, keyboard_test=True), commit)
        with self.assertRaises(ValueError):
            check_resume(child, dict(commit, config=dict(parent, intervention='keyboard')))

    def test_repeated_pause_reset_checkpoint_without_new_update(self):
        from flax import struct
        import numpy as np

        @struct.dataclass
        class State:
            step: object
            params: object

        state = State(np.array(0), {'weight': np.ones(2, np.float32)})
        with tempfile.TemporaryDirectory() as root:
            first = checkpoint_at_barrier(root, state, {'config': {}})
            second = checkpoint_at_barrier(root, state, {'config': {}})
            self.assertEqual(first, second)
            with self.assertRaises(ValueError):
                checkpoint_at_barrier(root, state.replace(params={'weight': np.zeros(2, np.float32)}), {})

    def test_committed_replay_hash_is_required(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'chunk.pkl'
            path.write_bytes(pickle.dumps([{'transition_id':0}]))
            parts=[{'path':str(path),'sha256':sha256(path)}]
            self.assertEqual(list(load_chunks(parts)),[[{'transition_id':0}]])
            path.write_bytes(pickle.dumps([{'transition_id':1}]))
            with self.assertRaises(ValueError):list(load_chunks(parts))


if __name__=='__main__':unittest.main()
