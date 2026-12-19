"""Durable restart transport tests with real Agentlace stores and no sockets."""

import copy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'serl_robot_infra'), str(ROOT / 'serl_launcher')]

from agentlace.trainer import TrainerClient, TrainerServer
from luoshi_env.contract import CAMERAS, SCHEMA, STATE_DIM
from luoshi_env.replay import commit_buffers, committed_snapshot, read_committed
from luoshi_env.training import DurableQueuedDataStore, commit_pending, enqueue_transition, restore_stores
from serl_launcher.utils.stage_runtime import confirmed_update


class ListStore:
    def __init__(self):
        self.rows = []

    def insert(self, row):
        self.rows.append(row)

    def batch_insert(self, rows):
        self.rows.extend(rows)


class RestartTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def pending(self, episode, offset=0, steps=8):
        observation = {name: np.zeros((1, 128, 128, 3), np.uint8) for name in CAMERAS}
        observation['state'] = np.zeros((1, STATE_DIM), np.float32)
        rows = [dict(observations=observation, next_observations=observation,
                     actions=np.zeros(12, np.float32), rewards=0., masks=1., dones=False,
                     infos=dict(schema=SCHEMA, episode_id=episode, step=i,
                                action_source='human' if i in (2, 3, 4) else 'policy'))
                for i in range(steps)]
        return dict(step=offset + steps - 1, online=rows,
                    demo=[dict(copy.deepcopy(r), dones=True) for r in rows
                          if r['infos']['action_source'] == 'human'])

    def server(self, cursors=None):
        server = TrainerServer.__new__(TrainerServer)
        server.data_stores, server.last_update_id_map = {}, {}
        for name in ('actor_env', 'actor_env_intvn'):
            server.register_data_store(name, ListStore())
        if cursors:
            server.last_update_id_map.update(cursors)
        return server

    def client(self, server, stores):
        client = TrainerClient.__new__(TrainerClient)
        client.data_store, client.data_stores_map = None, stores
        client.get_server_last_update_id = lambda name: server.last_update_id_map[name]

        def upload(name, payload):
            server.data_stores[name].batch_insert(payload['data'])
            server.last_update_id_map[name] = payload['last_id']
            return {'success': True}

        client._update_ds = upload
        return client

    def queues(self):
        return {name: DurableQueuedDataStore(100) for name in ('actor_env', 'actor_env_intvn')}

    def test_restart_backfills_commit_before_upload_once_with_separate_cursors(self):
        commit_buffers(self.root, self.pending('a'))
        commit_buffers(self.root, self.pending('b', offset=8))
        stores = self.queues()
        cursors = restore_stores(self.root, *stores.values())
        self.assertEqual(cursors, {'actor_env': 15, 'actor_env_intvn': 5})
        self.assertEqual([s.latest_data_id() for s in stores.values()], [15, 5])
        server = self.server({'actor_env': 7, 'actor_env_intvn': 2})
        client = self.client(server, stores)
        self.assertTrue(confirmed_update(client))
        self.assertTrue(confirmed_update(client))
        self.assertEqual([len(s.rows) for s in server.data_stores.values()], [8, 3])
        self.assertEqual(server.last_update_id_map, cursors)

    def test_learner_restart_does_not_reupload_retained_actor_queue(self):
        commit_buffers(self.root, self.pending('a'))
        stores = self.queues()
        restore_stores(self.root, *stores.values())
        server = self.server()
        server.data_stores['actor_env_intvn'].rows.extend(['initial-demo'] * 10)
        cursors = restore_stores(self.root, *server.data_stores.values())
        server.last_update_id_map.update(cursors)
        self.assertTrue(confirmed_update(self.client(server, stores)))
        self.assertEqual(cursors, {'actor_env': 7, 'actor_env_intvn': 2})
        self.assertEqual([len(s.rows) for s in server.data_stores.values()], [8, 13])

    def test_restore_uses_one_snapshot_when_a_new_commit_arrives(self):
        commit_buffers(self.root, self.pending('a'))
        fixed = committed_snapshot(self.root)
        commit_buffers(self.root, self.pending('b', offset=8))
        stores = self.queues()
        with patch('luoshi_env.training.committed_snapshot', return_value=fixed):
            cursors = restore_stores(self.root, *stores.values())
        self.assertEqual(cursors, {'actor_env': 7, 'actor_env_intvn': 2})
        self.assertEqual([len(s) for s in stores.values()], [8, 3])

    def test_queue_overrun_and_learner_ahead_fail_instead_of_silent_data_loss(self):
        store = DurableQueuedDataStore(2)
        for i in range(4):
            store.insert(i)
        with self.assertRaisesRegex(RuntimeError, 'behind retained'):
            store.get_latest_data(0)
        with self.assertRaisesRegex(RuntimeError, 'ahead of durable'):
            store.get_latest_data(4)
        self.assertEqual(store.get_latest_data(1), [2, 3])

    def test_budget_cut_marks_same_boundary_in_queue_and_archive(self):
        source = self.pending('cut', steps=4)['online']
        pending = dict(online=[], demo=[], step=-1)
        stores = self.queues()
        for step, row in enumerate(source):
            enqueue_transition(pending, row, step, *stores.values())
        source[-1]['actions'][0] = 1.  # Reusing environment arrays cannot mutate saved rows.
        commit_pending(self.root, pending, interrupted=True)
        self.assertTrue(stores['actor_env'].get_latest_data(-1)[-1]['dones'])
        self.assertEqual(stores['actor_env'].get_latest_data(-1)[-1]['masks'], 1.)
        archived = read_committed(self.root, 'buffer')
        self.assertTrue(archived[-1]['dones'])
        self.assertEqual(archived[-1]['actions'][0], 0.)

    def test_natural_terminal_keeps_reward_and_mask_in_both_queue_and_archive(self):
        source = self.pending('success', steps=4)['online']
        source[-1].update(dones=True, rewards=1., masks=0.)
        pending = dict(online=[], demo=[], step=-1)
        stores = self.queues()
        for step, row in enumerate(source):
            enqueue_transition(pending, row, step, *stores.values())
        commit_pending(self.root, pending)
        for row in (stores['actor_env'].get_latest_data(-1)[-1], read_committed(self.root, 'buffer')[-1]):
            self.assertEqual((row['dones'], row['masks'], row['rewards']), (True, 0., 1.))
        self.assertTrue(all(row['dones'] for row in stores['actor_env_intvn'].get_latest_data(-1)))


if __name__ == '__main__':
    unittest.main()
