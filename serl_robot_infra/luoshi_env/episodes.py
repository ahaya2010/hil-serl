"""Configured HIL episodes and atomic full/demo/intervention buffer commits."""

import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import pickle
import uuid

import cv2
import numpy as np

from usb_insertion.recording import atomic_json, read_steps, _sync_directory
from .data import Journal
from .replay import _same
from .cartesian_control import load_teleop_reference
from .images import policy_image

SCHEMA = 'luoshi-hil-v2'
LEGACY_SCHEMA = 'luoshi-right-hil-v1'
SCHEMAS = (SCHEMA, LEGACY_SCHEMA)
FOLDERS = ('buffer', 'demo_buffer', 'intervention_buffer')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def file_hash(path):
    checksum = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            checksum.update(block)
    return checksum.hexdigest()


def check_buffer_contract(directory, expected):
    if (Path(directory) / 'view.json').exists():
        raise ValueError('Frozen training view is read-only; record into the original collection pool')
    for path in (Path(directory)/'commits').glob('*.json'):
        if json.loads(path.read_text())['contract_sha256'] != expected:
            raise ValueError('Buffer uses a different robot/camera/backend/action-speed contract; choose a new --buffers directory')


def buffer_counts(directory):
    """Count commit metadata without loading all previous image trajectories."""
    counts = dict.fromkeys(FOLDERS, 0)
    for path in (Path(directory)/'commits').glob('*.json'):
        manifest = json.loads(path.read_text())
        if manifest['schema'] not in SCHEMAS:
            raise ValueError('Wrong buffer schema')
        for folder in FOLDERS:
            count = manifest['buffers'][folder]['count']
            if type(count) is not int or count < 0:
                raise ValueError('Invalid committed buffer count')
            counts[folder] += count
    return counts



def observation(root, aligned, task=None, camera_images=None):
    robots = [aligned['robot']] if task is None else [aligned['robots'][arm] for arm in task['arm_order']]
    states = []
    for robot in robots:
        tcp = np.asarray(robot['tcp']).reshape(4,4)
        states.append(np.r_[robot['q'], robot['dq'], tcp[:3,3], tcp[:3,:2].ravel()])
    result = dict(state=np.concatenate(states).astype(np.float32)[None])
    channels = [('wrist','right_wrist'), ('scene','scene')] if task is None else [(k,k) for k in task['images']]
    for name, source in channels:
        reference = aligned['cameras'][source]
        spec = None if task is None else task['images'][name].get('preprocess')
        if camera_images is not None:
            if reference.get('image_preprocess') != (spec or {}):
                raise ValueError('Published camera preprocessing differs from session contract')
            rgb = camera_images[source][reference['file']]
            if rgb.shape != (128,128,3) or rgb.dtype != np.uint8:
                raise ValueError('Invalid cached policy image')
            result[name] = rgb[None]
        else:
            with np.load(Path(root)/reference['file'], allow_pickle=False) as frame:
                result[name] = policy_image(frame['rgb'], spec)[None]
    return result


def validate_receipt(previous, following, command, action, backend):
    start, end = previous['cutoff_monotonic_ns'], following['cutoff_monotonic_ns']
    if not 35 <= (end-start)/1e6 <= 90:
        raise ValueError('Transition interval outside 35..90 ms')
    if (command['sequence'] != command.get('accepted_sequence') or not command.get('accepted')
            or not np.array_equal(np.asarray(command['action'],np.float32), np.asarray(action,np.float32))
            or command.get('sent_to_robot') != (backend == 'live')
            or command['source'] not in ('policy','human','hold')):
        raise ValueError('Action dispatch provenance mismatch')
    if 'robots' in following:
        order = command['arm_order']
        if set(order) != set(following['robots']) or set(order) != set(command['arms']):
            raise ValueError('Command/feedback arm identity mismatch')
        for index, arm in enumerate(order):
            receipt = command['arms'][arm]
            actual = following['robots'][arm]
            if (receipt['sequence'] != command['sequence'] or receipt['epoch'] != command['epoch']
                    or receipt['source'] != command['source']
                    or not np.array_equal(np.asarray(receipt['action'],np.float32), np.asarray(action[index*6:(index+1)*6],np.float32))
                    or actual.get('applied') != receipt):
                raise ValueError('Per-arm executed action differs from transition')
            if not start <= receipt['sent_monotonic_ns'] <= receipt['dispatched_monotonic_ns'] <= actual['host_received_monotonic_ns'] <= end:
                raise ValueError('Action/next-feedback causal ordering mismatch')
    elif not start <= command['sent_monotonic_ns'] <= command['dispatched_monotonic_ns'] <= following['robot']['host_received_monotonic_ns'] <= end:
        raise ValueError('Action/next-feedback causal ordering mismatch')
    for aligned in (previous, following):
        cutoff = aligned['cutoff_monotonic_ns']
        state_rows = [('robot',row) for row in aligned['robots'].values()] if 'robots' in aligned else [('robot',aligned['robot'])]
        for source, row in [*state_rows, *aligned['cameras'].items()]:
            if not row['host_received_monotonic_ns'] <= row['host_available_monotonic_ns'] <= row['parent_received_monotonic_ns'] <= cutoff:
                raise ValueError('Noncausal sensor reference')
            if (cutoff-row['host_received_monotonic_ns'])/1e6 > (50 if source=='robot' else 100):
                raise ValueError('Stale sensor reference')


def episode_rows(directory):
    directory = Path(directory)
    session = json.loads((directory/'session.json').read_text())
    if session.get('schema') not in SCHEMAS or digest(session['contract']) != session['contract_sha256']:
        raise ValueError('Wrong episode schema/contract')
    final_path = directory/'episode.json'
    if session.get('recording_durability') in ('fsync_on_close_v1', 'async_memory_v2'):
        if not final_path.is_file():
            raise ValueError('Deferred recording has not completed final disk sync')
        for name in session['contract']['images']:
            summary_path = directory.parent/name/'summary.json'
            summary = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
            if (summary.get('status') != 'passed' or summary.get('durable') is not True
                    or summary.get('storage_sync') != 'on_close'):
                raise ValueError('Camera final disk sync not confirmed: '+name)
            if session['recording_durability'] == 'async_memory_v2' and (
                    summary.get('publication') != 'memory_before_disk'
                    or summary.get('published_frames') != summary.get('frames')):
                raise ValueError('Camera memory publication/disk counts differ: '+name)
    final = json.loads(final_path.read_text()) if final_path.exists() else dict(outcome='interrupted',reason='missing_final_marker')
    if final['outcome'] not in ('success', 'failure', 'aborted', 'unlabelled', 'interrupted'):
        raise ValueError('Invalid episode outcome')
    recorded = list(read_steps(directory))
    if final_path.exists() and final['steps'] != len(recorded):
        raise ValueError('Episode committed step count mismatch')
    images = tuple(session['contract']['images'])
    obs_keys = ('state', *images)
    state_shape = tuple(session['contract']['state_shape'])
    action_shape = tuple(session['contract']['action_shape'])
    rows, previous_next, previous_sequence, previous_epoch, previous_end = [], None, -1, -1, None
    for index, (arrays, meta) in enumerate(recorded):
        obs = {k:arrays['obs_'+k] for k in obs_keys}
        nxt = {k:arrays['next_'+k] for k in obs}
        for value in (obs,nxt):
            if value['state'].shape != state_shape or not np.isfinite(value['state']).all():
                raise ValueError('Invalid recorded robot state')
            if any(value[k].shape != (1,128,128,3) or value[k].dtype != np.uint8 for k in images):
                raise ValueError('Invalid image contract')
        action, command = arrays['action'], meta['command']
        if action.shape != action_shape or not np.isfinite(action).all() or np.any(np.abs(action)>1):
            raise ValueError('Invalid normalized action')
        validate_receipt(meta['observation_timing'], meta['timing'], command, action, session['backend'])
        if previous_end is not None and meta['observation_timing']['cutoff_monotonic_ns'] != previous_end:
            raise ValueError('Gap between transition observation times')
        if previous_next is not None and not _same(previous_next, obs):
            raise ValueError('Noncontiguous episode observations')
        if (command['sequence'] != previous_sequence + 1 or command['epoch'] < previous_epoch
                or (rows and command['source'] != rows[-1]['infos']['action_source'] and command['epoch'] <= previous_epoch)):
            raise ValueError('Nonmonotonic sequence/source epoch')
        terminal = index == len(recorded)-1
        terminated = terminal and final['outcome'] in ('success','failure')
        truncated = terminal and not terminated
        infos = dict(schema=session['schema'], episode_id=session['episode_id'], step=index,
            action_source=command['source'], takeover_id=command['takeover_id'], control_epoch=command['epoch'],
            policy_kind=command['policy_kind'], policy_version=command['policy_version'],
            backend=session['backend'], input_origin=session['input_origin'],
            source_domain='real' if session['backend']=='live' else session['backend'],
            contract_sha256=session['contract_sha256'],
            terminated=terminated, truncated=truncated,
            command_sequence=command['sequence'], outcome=final['outcome'] if terminal else None)
        if session['schema'] == LEGACY_SCHEMA:
            infos['task_training_eligible'] = False
        if 'force_telemetry' in meta:
            infos['force_telemetry'] = meta['force_telemetry']
        if session.get('payload_reference'):
            infos['runtime_payloads'] = {arm: spec['load'] for arm, spec in session['payload_reference'].items()}
        if command.get('input_recovery_hold') or any(
                r.get('input_recovery_interrupted') for r in command.get('arms', {}).values()):
            infos['input_recovery_hold'] = True
        if session.get('task_objective') == 'insertion_only':
            infos['task_objective'] = 'insertion_only'
            infos['reward_source'] = ('visual_insertion' if final.get('reason') ==
                                     'visual_insertion_probability_gt_0.85' else 'operator_or_timeout')
        rows.append(dict(observations=obs, actions=action.astype(np.float32), next_observations=nxt,
            rewards=float(terminal and final['outcome']=='success'), masks=float(not terminated), dones=terminal, infos=infos))
        previous_next, previous_sequence, previous_epoch = nxt, command['sequence'], command['epoch']
        previous_end = meta['timing']['cutoff_monotonic_ns']
    return session, final, rows


def reviewed_rows(final, rows, reviews):
    """Apply explicit offline terminal labels without rewriting raw evidence."""
    if not reviews:
        return final, rows
    if not rows or final['outcome'] not in ('success', 'failure', 'unlabelled'):
        raise ValueError('Cannot relabel empty, aborted or interrupted episodes; exclude and re-record')
    for review in reviews:
        if review['outcome'] not in ('success', 'failure') or not review.get('reason', '').strip():
            raise ValueError('Offline review needs success/failure and a nonempty reason')
    review = reviews[-1]
    final = dict(final, outcome=review['outcome'], reason='offline_review: '+review['reason'])
    rows = [dict(row, infos=dict(row['infos'])) for row in rows]
    last = rows[-1]
    last.update(rewards=float(final['outcome'] == 'success'), masks=0., dones=True)
    last['infos'].update(terminated=True, truncated=False, outcome=final['outcome'],
                         label_source='offline_human_review', label_reason=review['reason'])
    return final, rows


def raw_identity(directory):
    directory = Path(directory)
    return dict(raw_steps_sha256={p.name:file_hash(p) for p in directory.glob('step-*.npz')},
                session_sha256=file_hash(directory/'session.json'),
                terminal_marker_sha256=file_hash(directory/'episode.json')
                if (directory/'episode.json').exists() else None)


def verify_episode_commit(episode, buffers, *, allow_diagnostic=False):
    """Bind a raw episode to its exact committed (possibly reviewed) replay."""
    session, recorded_final, rows = episode_rows(episode)
    marker = Path(buffers)/'commits'/(session['episode_id']+'.json')
    if not marker.is_file():
        raise ValueError('Episode is not committed in the specified buffers: '+session['episode_id'])
    manifest = json.loads(marker.read_text())
    for key, value in raw_identity(episode).items():
        if manifest.get(key) != value:
            raise ValueError('Raw episode differs from committed evidence: '+key)
    if any(manifest[key] != session[key] for key in
           ('episode_id', 'contract_sha256', 'backend', 'mode', 'input_origin')):
        raise ValueError('Episode/commit identity mismatch')
    final, rows = reviewed_rows(recorded_final, rows, manifest.get('reviews', []))
    if manifest['final'] != final:
        raise ValueError('Episode/commit terminal label mismatch')
    actual = read_buffers(buffers, allow_diagnostic=allow_diagnostic,
                          episode_ids={session['episode_id']})
    # runtime_payloads was added as derived telemetry after early v5 exports.
    # Preserve exact verification of all originally recorded fields; do not
    # require this additive field to exist in older, hash-verified buffers.
    if len(rows) == len(actual['buffer']):
        for row, committed in zip(rows, actual['buffer']):
            if 'runtime_payloads' not in committed['infos']:
                row['infos'].pop('runtime_payloads', None)
    if not _same(routed_rows(session, final, rows), actual):
        raise ValueError('Raw episode transitions differ from committed replay')
    return manifest, actual


def routed_rows(session, final, rows):
    demo = rows if (session['mode']=='demo' and final['outcome']=='success'
                    and all(r['infos']['action_source']=='human' or r['infos'].get('input_recovery_hold')
                            for r in rows)) else []
    # Each correction retains its own actual next observation. Do not concatenate
    # two separated intervention fragments inside an image-efficient replay.
    interventions = [dict(copy.deepcopy(r), dones=True) for r in rows
                     if session['mode']=='online' and r['infos']['action_source']=='human'
                     and not r['infos'].get('input_recovery_hold')
                     and r['infos']['takeover_id'] > 0]
    return dict(buffer=rows, demo_buffer=demo, intervention_buffer=interventions)


def export_episode(directory, output, *, reviews=()):
    session, final, rows = episode_rows(directory)
    if session.get('purpose') == 'reset':
        raise ValueError('Independent reset episodes cannot be exported as task experience')
    recorded_final = final
    final, rows = reviewed_rows(final, rows, reviews)
    output = Path(output)
    if (output / 'view.json').exists():
        raise ValueError('Cannot export into a frozen training view')
    output.mkdir(parents=True, exist_ok=True)
    identifier = session['episode_id']
    if not identifier or Path(identifier).name != identifier:
        raise ValueError('Unsafe episode ID')
    with (output/'.writer.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        commits = output/'commits'
        commits.mkdir(exist_ok=True)
        marker = commits/(identifier+'.json')
        if marker.exists():
            raise ValueError('Episode already committed')
        check_buffer_contract(output, session['contract_sha256'])
        routed = routed_rows(session, final, rows)
        archive_name = identifier + '-' + uuid.uuid4().hex + '.pkl'
        manifest = dict(schema=session['schema'], episode_id=identifier, episode_path=str(Path(directory).resolve()),
            contract_sha256=session['contract_sha256'], backend=session['backend'], mode=session['mode'],
            input_origin=session['input_origin'], final=final,
            **raw_identity(directory),
            buffers={})
        if session['schema'] == LEGACY_SCHEMA:
            manifest['task_training_eligible'] = False
        if reviews:
            manifest.update(recorded_final=recorded_final, reviews=list(reviews))
        for folder in FOLDERS:
            target = output/folder
            target.mkdir(exist_ok=True)
            path = target/archive_name
            with path.open('xb') as stream:
                pickle.dump(routed[folder], stream, protocol=pickle.HIGHEST_PROTOCOL)
                stream.flush()
                os.fsync(stream.fileno())
            _sync_directory(target)
            manifest['buffers'][folder] = dict(file=str(path.relative_to(output)), count=len(routed[folder]), sha256=file_hash(path))
        _sync_directory(output)
        atomic_json(marker, manifest)  # Visibility boundary only after all three files are durable.
    return manifest


def read_buffers(directory, *, allow_diagnostic=False, episode_ids=None):
    directory = Path(directory)
    result = {folder:[] for folder in FOLDERS}
    seen, identity = set(), None
    markers = sorted((directory/'commits').glob('*.json'))
    if episode_ids is not None:
        episode_ids = set(episode_ids)
        if episode_ids - {p.stem for p in markers}:
            raise ValueError('Requested episode is not committed in buffers')
        markers = [p for p in markers if p.stem in episode_ids]
    for marker in markers:
        manifest = json.loads(marker.read_text())
        if manifest['schema'] not in SCHEMAS or marker.stem != manifest['episode_id']:
            raise ValueError('Wrong buffer schema')
        if manifest['backend'] != 'live' and not allow_diagnostic:
            raise ValueError('Shadow/synthetic records require explicit diagnostic opt-in')
        if identity is not None and identity != manifest['contract_sha256']:
            raise ValueError('Mixed replay contracts')
        identity = manifest['contract_sha256']
        batch = {}
        for folder in FOLDERS:
            entry = manifest['buffers'][folder]
            path = directory/entry['file']
            if path.parent != directory/folder or file_hash(path) != entry['sha256']:
                raise ValueError('Corrupt or invalid committed replay path')
            with path.open('rb') as stream:
                batch[folder] = pickle.load(stream)  # Local trusted artifacts only, after hash verification.
            if len(batch[folder]) != entry['count']:
                raise ValueError('Replay count mismatch')
        for row in batch['buffer']:
            key = (row['infos']['episode_id'], row['infos']['step'])
            if key in seen or key[0] != manifest['episode_id'] or row['infos']['schema'] != manifest['schema']:
                raise ValueError('Duplicate/invalid transition identity')
            seen.add(key)
        expected = routed_rows(manifest, manifest['final'], batch['buffer'])
        if not _same(expected, batch):
            raise ValueError('Demo/intervention routing differs from full trajectory')
        for folder in FOLDERS:
            result[folder].extend(batch[folder])
    return result


def main():
    """Rebuild buffers from committed episode steps, including interrupted runs."""
    import argparse
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument('--episode',type=Path,required=True)
    parser.add_argument('--buffers',type=Path,required=True)
    args = parser.parse_args()
    repository = Path(__file__).resolve().parents[2]
    if args.buffers.resolve()==repository/'xcore' or repository/'xcore' in args.buffers.resolve().parents:
        parser.error('Output must be outside xcore')
    manifest = export_episode(args.episode,args.buffers)
    print(json.dumps(dict(episode_id=manifest['episode_id'],final=manifest['final'],buffers=manifest['buffers']),indent=2))


if __name__=='__main__':
    main()
