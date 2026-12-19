"""Durable episodes and explicit, disjoint exports for HIL-SERL/BC."""

import copy
import json
import os
from pathlib import Path
import pickle
from queue import Empty, Queue
import random

import numpy as np

from .contract import ARMS, CAMERAS, SCHEMA, STATE_DIM, digest, file_digest
from usb_insertion.recording import EpisodeWriter, atomic_json, read_steps
from usb_insertion.sources import Worker
from .receipts import validate_transition


class Journal:
    def __init__(self, directory, session, *, defer_sync=False):
        self.writer = EpisodeWriter(directory, session, defer_sync=defer_sync)
        self.queue = Queue(maxsize=16)
        self.finished = False

        def consume(stop):
            while not stop.is_set() or not self.queue.empty():
                try:
                    arrays, meta = self.queue.get(timeout=.05)
                except Empty:
                    continue
                self.writer.append(arrays, meta)
                self.queue.task_done()
        self.worker = Worker(consume, 'hil-journal')

    def append(self, obs, action, next_obs, meta, raw=None):
        self.worker.check()
        arrays = {**{'obs_' + k: v for k, v in obs.items()},
                  **{'next_' + k: v for k, v in next_obs.items()}, 'action': action,
                  **{'raw_' + k: v for k, v in (raw or {}).items()}}
        self.queue.put_nowait((copy.deepcopy(arrays), copy.deepcopy(meta)))

    def finish(self, outcome, reason):
        if not self.finished:
            self.worker.close()
            if self.worker.error:
                raise self.worker.error
            self.writer.finish(outcome, reason)
            self.finished = True


def episode_transitions(directory, *, allow_synthetic=False):
    directory = Path(directory)
    session = json.loads((directory/'session.json').read_text())
    final = json.loads((directory/'episode.json').read_text())
    if session.get('hil_schema') != SCHEMA:
        raise ValueError('Not a luoshi dual-arm HIL episode: ' + str(directory))
    if digest(session['contract']) != session['contract_sha256']:
        raise ValueError('Session contract hash mismatch')
    if session['simulated'] and not allow_synthetic:
        raise ValueError('Synthetic diagnostics cannot enter real datasets')
    if final['outcome'] not in ('success', 'failure'):
        raise ValueError('Only complete human-labelled success/failure episodes can be exported')
    if final['steps'] < 1:
        raise ValueError('Missing committed transitions')
    transitions = []
    previous_next = None
    previous_time = None
    previous_sequence, previous_epoch, previous_source = -1, -1, None
    needed = ['action', *['obs_' + k for k in ('state', *CAMERAS)],
              *['next_' + k for k in ('state', *CAMERAS)]]
    for index, (arrays, meta) in enumerate(read_steps(directory, array_keys=needed)):
        action = arrays['action']
        cmd = meta['command']
        if (action.shape != (12,) or not np.isfinite(action).all() or np.max(np.abs(action)) > 1
                or not cmd.get('accepted') or cmd.get('accepted_sequence') != cmd.get('sequence')
                or not np.allclose(action, cmd['action'], atol=1e-7, rtol=0)):
            raise ValueError('Invalid/unacknowledged action')
        if not session['simulated'] and not cmd.get('sent_to_robot'):
            raise ValueError('Real episode contains an unsent command')
        obs = {k: arrays['obs_' + k] for k in ('state', *CAMERAS)}
        next_obs = {k: arrays['next_' + k] for k in obs}
        for value in (obs, next_obs):
            if value['state'].shape != (1, STATE_DIM) or not np.isfinite(value['state']).all():
                raise ValueError('Invalid measured state')
            for key in CAMERAS:
                if value[key].shape != (1, 128, 128, 3) or value[key].dtype != np.uint8:
                    raise ValueError('Invalid image contract')
        if previous_next is not None and any(not np.array_equal(previous_next[k], obs[k]) for k in obs):
            raise ValueError('Non-contiguous observations within episode')
        start = meta['observation_timing']['decision_monotonic_ns']
        end = meta['timing']['decision_monotonic_ns']
        validate_transition(cmd, action, meta['action_source'], meta['control_epoch'],
                            meta['observation_timing'], meta['timing'], session['contract']['timing'],
                            simulated=session['simulated'])
        if (not start <= cmd['sent_monotonic_ns'] <= cmd['accepted_monotonic_ns'] <= end
                or not 35 <= (end - start)/1e6 <= 75
                or (previous_time is not None and start != previous_time)):
            raise ValueError('Invalid transition timing/command ordering')
        if set(cmd.get('arms', {})) != set(ARMS):
            raise ValueError('Both arm dispatch receipts required')
        for arm in ARMS:
            ack = cmd['arms'][arm]
            if (ack.get('sequence') != cmd['sequence']
                    or not cmd['sent_monotonic_ns'] <= ack['dispatched_monotonic_ns'] <= end
                    or ack.get('control_epoch') != meta['control_epoch']
                    or (not session['simulated'] and not ack.get('dispatched_to_sdk'))):
                raise ValueError('Invalid dual-arm dispatch/epoch')
        if set(meta.get('arm_sources', {})) != set(ARMS):
            raise ValueError('Per-arm sources required')
        table_fixed = session['contract'].get('task_layout') == 'table_fixed_left'
        policy_sources = {'left': 'policy', 'right': 'hold' if table_fixed else 'policy'}
        if table_fixed and (np.any(action[6:]) or meta['arm_sources']['right'] != 'hold'):
            raise ValueError('Table task contains a right-arm command/source')
        if (any(s not in ('policy', 'human', 'hold') for s in meta['arm_sources'].values())
                or (meta['action_source'] == 'human' and 'policy' in meta['arm_sources'].values())
                or (meta['action_source'] == 'policy' and meta['arm_sources'] != policy_sources)):
            raise ValueError('Mixed whole-pair control source')
        if cmd['source'] != meta['action_source'] or cmd['control_epoch'] != meta['control_epoch']:
            raise ValueError('Command provenance mismatch')
        terminal = index == final['steps']-1
        if bool(meta['terminal']) != terminal:
            raise ValueError('Episode terminal boundary mismatch')
        label_source = 'synthetic_operator' if session['simulated'] else 'human'
        if terminal and (meta['outcome'] != final['outcome'] or meta['label_source'] != label_source):
            raise ValueError('Final label is missing/inconsistent')
        source = meta['action_source']
        if source not in ('human', 'policy'):
            raise ValueError('Unknown action source')
        if (cmd['sequence'] <= previous_sequence or meta['control_epoch'] < previous_epoch
                or (previous_source is not None and source != previous_source
                    and meta['control_epoch'] <= previous_epoch)):
            raise ValueError('Non-monotonic command/control source sequence')
        infos = dict(episode_id=session['episode_id'], step=index, action_source=source,
                     intervention_source=source, policy_version=meta['policy_version'],
                     task=session['contract']['task'], contract_sha256=session['contract_sha256'],
                     succeed=terminal and final['outcome']=='success')
        infos.update(schema=SCHEMA, arm_sources=meta['arm_sources'],
                     control_epoch=meta['control_epoch'], takeover_id=meta['takeover_id'],
                     source_domain='synthetic' if session['simulated'] else 'real')
        if source == 'human':
            infos['intervene_action'] = action.copy()
        transitions.append(dict(observations=obs, actions=action.astype(np.float32),
            next_observations=next_obs, rewards=float(terminal and final['outcome']=='success'),
            masks=float(not terminal), dones=terminal, infos=infos))
        previous_next, previous_time = next_obs, end
        previous_sequence, previous_epoch, previous_source = cmd['sequence'], meta['control_epoch'], source
    if len(transitions) != final['steps']:
        raise ValueError('Missing/extra committed transitions')
    return session, final, transitions


def _pickle(path, transitions):
    with Path(path).open('xb') as stream:
        pickle.dump(transitions, stream, protocol=pickle.HIGHEST_PROTOCOL)
        stream.flush()
        os.fsync(stream.fileno())
    return file_digest(path)


def export_dataset(episodes, output, *, validation_episodes=5, test_episodes=5,
                   seed=42, allow_synthetic=False):
    """Only complete successful collect episodes seed BC/demo; failures stay audited."""
    output = Path(output)
    records, skipped, expected = [], [], None
    for directory in sorted(map(Path, episodes)):
        if not (directory/'episode.json').exists():
            skipped.append(dict(path=str(directory), reason='interrupted'))
            continue
        final = json.loads((directory/'episode.json').read_text())
        if final['outcome'] not in ('success', 'failure'):
            skipped.append(dict(path=str(directory), reason=final['outcome']))
            continue
        session, final, rows = episode_transitions(directory, allow_synthetic=allow_synthetic)
        if expected is not None and session['contract_sha256'] != expected:
            raise ValueError('Mixed tasks/calibration/controllers/backends; export separately')
        expected = session['contract_sha256']
        if session['mode'] != 'collect' or any(r['infos']['action_source'] != 'human' for r in rows):
            skipped.append(dict(path=str(directory), reason='online/evaluation episode; not initial demonstration'))
            continue
        if final['outcome'] != 'success':
            skipped.append(dict(path=str(directory), reason='failure'))
            continue
        records.append((directory, session, rows))
    if min(validation_episodes, test_episodes) < 1 or len(records) <= validation_episodes + test_episodes:
        raise ValueError('Need at least one train episode plus nonempty validation and test splits')
    ids = [s['episode_id'] for _, s, _ in records]
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate episode IDs')
    random.Random(seed).shuffle(records)
    splits = dict(validation=records[:validation_episodes],
                  test=records[validation_episodes:validation_episodes+test_episodes],
                  train=records[validation_episodes+test_episodes:])
    output.mkdir(parents=True, exist_ok=False)
    exports = {}
    for split, items in splits.items():
        rows = [row for _, _, episode in items for row in episode]
        name = split+'.pkl'
        checksum = _pickle(output/name, rows)
        exports[split] = dict(file=name, sha256=checksum, transitions=len(rows),
            episodes=[dict(episode_id=s['episode_id'], source=str(p.resolve())) for p, s, _ in items])
    manifest = dict(status='passed', schema=SCHEMA, task_version=records[0][1]['contract']['task_version'],
        contract=records[0][1]['contract'], contract_sha256=expected, synthetic=records[0][1]['simulated'],
        bc_exports=exports, seed=seed, skipped=skipped)
    atomic_json(output/'manifest.json', manifest)
    return manifest


def buffer_routes(transition):
    """Preserve each isolated correction's own next image in efficient replay."""
    correction = None
    if transition.get('infos', {}).get('action_source') == 'human':
        correction = dict(transition, dones=True)
    return transition, correction
