"""Replay restoration and transport cursors for the durable dual-arm run."""

import copy

from agentlace.data.data_store import QueuedDataStore

from .replay import commit_buffers, committed_snapshot, iter_committed_pairs


def enqueue_transition(pending, transition, step, online_store, correction_store):
    """Freeze environment arrays once, sharing saved rows with transport queues."""
    row = copy.deepcopy(transition)
    online_store.insert(row)
    pending['online'].append(row)
    pending['step'] = step
    if row['infos']['action_source'] == 'human':
        correction = dict(row, dones=True)
        correction_store.insert(correction)
        pending['demo'].append(correction)


def commit_pending(directory, pending, interrupted=False):
    """Give transport queues and durable archives the same episode boundary."""
    if interrupted and pending['online']:
        pending['online'][-1]['dones'] = True
        if pending['demo']:
            pending['demo'][-1]['dones'] = True
    commit_buffers(directory, pending, interrupted=interrupted)


class DurableQueuedDataStore(QueuedDataStore):
    """Refuse an acknowledgement gap instead of silently dropping transitions."""

    def get_latest_data(self, from_id):
        with self._lock:
            latest = self.latest_seq_id
            first = self._seq_id_queue[0] if self._seq_id_queue else latest + 1
        if from_id > latest:
            raise RuntimeError('Learner cursor is ahead of durable actor data; stop both roles and restore the same run')
        if from_id < first - 1:
            raise RuntimeError('Learner is behind retained actor data; restart learner to restore committed archives')
        return super().get_latest_data(from_id)


def restore_stores(directory, online_store, correction_store):
    """Restore both stores from one manifest snapshot and return their cursors.

    Actor queues start empty at -1; inserting the committed history gives each
    store its own contiguous sequence. Bounded queues retain the newest tail.
    Learner correction stores may already contain initial demonstrations, which
    are deliberately excluded from the actor transport cursor.
    """
    snapshot = committed_snapshot(directory)
    for _, batch in iter_committed_pairs(directory, snapshot=snapshot):
        for row in batch['buffer']:
            online_store.insert(row)
        for row in batch['demo_buffer']:
            correction_store.insert(row)
    return {'actor_env': snapshot['online_count'] - 1,
            'actor_env_intvn': snapshot['correction_count'] - 1}
