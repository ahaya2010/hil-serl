"""Offline evidence checks for the common arm/camera recording contract."""
import json
from functools import lru_cache
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np

from .episodes import episode_rows, file_hash, verify_episode_commit
from .session_config import spaces
from .images import policy_image
from usb_insertion.recording import atomic_json, read_steps


def distribution(values):
    if not values:
        return None
    return dict(zip(('min','p50','p95','max'),map(float,np.percentile(values,[0,50,95,100]))))


def replay_video(run, output, task):
    keys=list(task['images'])
    # H.264 is compatible with VS Code's media preview; OpenCV's mp4v is not.
    # Keep the 300px canvas instead of padding it to a 16px macroblock boundary.
    writer=imageio.get_writer(output/'replay.mp4',fps=20,codec='libx264',quality=8,
                              pixelformat='yuv420p',macro_block_size=1,
                              output_params=['-movflags','+faststart'])
    count=0
    try:
        for arrays,meta in read_steps(run/'episode'):
            frame=np.zeros((300,320*len(keys),3),np.uint8)
            for index,key in enumerate(keys):
                rgb=cv2.resize(arrays['obs_'+key][0],(320,240))
                frame[:240,index*320:(index+1)*320]=rgb
                cv2.putText(frame,key,(index*320+8,260),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1)
            command=meta['command']
            label=f"{task['backend']} | step {count} | {command['source']} | takeover {command['takeover_id']}"
            cv2.putText(frame,label,(8,285),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1)
            writer.append_data(frame);count+=1
    finally:
        writer.close()
    reader=cv2.VideoCapture(str(output/'replay.mp4'))
    decoded=0
    try:
        while reader.read()[0]:
            decoded+=1
    finally:
        reader.release()
    if decoded!=count:
        raise ValueError('Replay video decode count mismatch')
    return count


def verify(run, buffers, output, allow_synthetic=False, *, video=True):
    run,output=Path(run),Path(output)
    output.mkdir(parents=True,exist_ok=False)
    session,final,rows=episode_rows(run/'episode')
    task=session['contract']
    manifest,stores=verify_episode_commit(run/'episode',buffers,allow_diagnostic=allow_synthetic)
    reports={arm:json.loads((run/'robots'/arm/'report.json').read_text()) for arm in task['arm_order']}
    feedback={arm:{r['sequence']:r for r in json.loads((run/'robots'/arm/'feedback.json').read_text())} for arm in task['arm_order']}
    commands={arm:{r['sequence']:r for r in json.loads((run/'robots'/arm/'submitted.json').read_text())} for arm in task['arm_order']}
    hashes={}
    @lru_cache(maxsize=8)
    def checked_frame(relative_file, camera):
        path=run/relative_file
        if run.resolve() not in path.resolve().parents:
            raise ValueError('Image reference outside episode')
        hashes[relative_file]=file_hash(path)
        with np.load(path,allow_pickle=False) as frame:
            metadata=json.loads(str(frame['metadata_json']))
            expected=policy_image(frame['rgb'],task['images'][camera].get('preprocess'))
            if 'policy_rgb' in frame:
                np.testing.assert_array_equal(frame['policy_rgb'],expected)
        return metadata,expected
    intervals,inference,skews=[],[],[]
    ages={key:[] for key in [*task['images'],*('robot:'+arm for arm in task['arm_order'])]}
    sources={}
    for arrays,meta in read_steps(run/'episode'):
        command=meta['command']
        sources[command['source']]=sources.get(command['source'],0)+1
        intervals.append((meta['timing']['cutoff_monotonic_ns']-meta['observation_timing']['cutoff_monotonic_ns'])/1e6)
        if meta.get('policy_inference_ms') is not None:
            inference.append(meta['policy_inference_ms'])
        if command['source']=='policy':
            from .policy_execution import execution_action
            expected_action = execution_action(meta['policy_proposed_action'], command.get('policy_speed_scale', 1.))
            np.testing.assert_array_equal(arrays['action'], expected_action.astype(np.float32))
        for arm in task['arm_order']:
            dispatched=meta['command']['arms'][arm]
            original=commands[arm][dispatched['sequence']]
            if any(dispatched[k]!=v for k,v in original.items()):
                raise ValueError('Recorded command differs from the worker submission')
        for prefix,timing in [('obs_',meta['observation_timing']),('next_',meta['timing'])]:
            receipt_times=[r['host_received_monotonic_ns'] for r in timing['cameras'].values()]
            skews.append((max(receipt_times)-min(receipt_times))/1e6)
            state=[]
            for arm in task['arm_order']:
                row=timing['robots'][arm]
                ages['robot:'+arm].append((timing['cutoff_monotonic_ns']-row['host_received_monotonic_ns'])/1e6)
                original=feedback[arm][row['sequence']]
                if any(row[k]!=v for k,v in original.items()):
                    raise ValueError('Recorded feedback differs from raw feedback')
                tcp=np.asarray(original['tcp']).reshape(4,4)
                state.append(np.r_[original['q'],original['dq'],tcp[:3,3],tcp[:3,:2].ravel()])
            np.testing.assert_array_equal(arrays[prefix+'state'],np.concatenate(state).astype(np.float32)[None])
            for camera in task['images']:
                ref=timing['cameras'][camera]
                expected_settings=task['images'][camera].get('image_settings')
                if expected_settings is not None and ref.get('camera_extra',{}).get('calibration',{}).get('image_settings') != expected_settings:
                    raise ValueError('Camera image settings readback differs from episode contract')
                ages[camera].append((timing['cutoff_monotonic_ns']-ref['host_received_monotonic_ns'])/1e6)
                metadata,expected=checked_frame(ref['file'],camera)
                if any(ref[k]!=v for k,v in metadata.items()):
                    raise ValueError('Camera metadata differs from raw frame')
                np.testing.assert_array_equal(arrays[prefix+camera],expected[None])
    if not all(report['cleanup_confirmed'] for report in reports.values()):
        raise ValueError('Robot cleanup not confirmed')
    grippers={}
    payloads={}
    if task['backend']=='live':
        from .payload import verify_load, verify_frames
        for arm,expected in task.get('payloads',{}).items():
            initial=json.loads((run/'robots'/arm/'initial-state.json').read_text())['toolset']
            configured=json.loads((run/'robots'/arm/'rt-payload.json').read_text())
            for actual in (initial,configured['before'],configured['after']):
                verify_load(actual['load'],expected)
                verify_frames(actual,initial)
            if not configured['rt_set_load_acknowledged'] or not (
                configured['requested_monotonic_ns']<=configured['acknowledged_monotonic_ns']
                <=configured['readback_monotonic_ns']<=commands[arm][0]['sent_monotonic_ns']):
                raise ValueError('RT load setup must finish before recorded motion commands')
            payloads[arm]=configured
        for arm in task['grippers']:
            initial=json.loads((run/'robots'/arm/'gripper-initial.json').read_text())
            final_state=json.loads((run/'robots'/arm/'gripper-final.json').read_text())
            if not initial['requested_monotonic_ns']<=initial['received_monotonic_ns']<=final_state['requested_monotonic_ns']<=final_state['received_monotonic_ns']:
                raise ValueError('Gripper boundary feedback time order mismatch')
            grippers[arm]=dict(initial=initial,final=final_state)
    from serl_launcher.data.data_store import MemoryEfficientReplayBufferDataStore
    observation_space,action_space=spaces(task)
    reloads={}
    for name,records in stores.items():
        if not records:
            reloads[name]=0;continue
        replay=MemoryEfficientReplayBufferDataStore(observation_space,action_space,
            capacity=2*len(records)+4,image_keys=tuple(task['images']))
        indexes=[]
        for row in records:
            replay.insert(row);indexes.append(replay._insert_index-1)
        class EveryIndex:
            def integers(self,high,size=None):
                if size!=len(indexes):
                    raise ValueError('Recorded replay transition became unsampleable')
                return np.array(indexes)
        replay._np_random=EveryIndex()
        restored=replay.sample(batch_size=len(records),pack_obs_and_next_obs=False)
        for k in ('actions','masks','rewards','dones'):
            np.testing.assert_array_equal(restored[k],np.array([r[k] for r in records]))
        for kind in ('observations','next_observations'):
            for key in records[0][kind]:
                np.testing.assert_array_equal(restored[kind][key],np.stack([r[kind][key] for r in records]))
        reloads[name]=len(records)
    report=dict(status='passed',episode_id=session['episode_id'],backend=session['backend'],
        arm_order=task['arm_order'],images=list(task['images']),transitions=len(rows),
        outcome=manifest['final']['outcome'],replay_transitions=reloads,referenced_raw_frames=len(hashes),
        actual_hil_serl_replay_checked=True,raw_commands_feedback_images_checked=True,
        receipt_time_causality_checked=True,exposure_synchronized=False,
        control_sources=sources,gripper_boundary_feedback=grippers,rt_payload_setup=payloads,
        interval_ms=distribution(intervals),inference_ms=distribution(inference),
        camera_receipt_skew_ms=distribution(skews),sensor_age_ms={k:distribution(v) for k,v in ages.items()},
        video_frames=replay_video(run,output,task) if video else None)
    if manifest.get('reviews'):
        report.update(recorded_outcome=final['outcome'],label_reviews=manifest['reviews'])
    atomic_json(output/'raw-image-hashes.json',hashes)
    atomic_json(output/'report.json',report)
    print(report,flush=True)
    return 0
