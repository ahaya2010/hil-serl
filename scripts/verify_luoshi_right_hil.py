#!/usr/bin/env python3
"""Offline right-arm replay audit, actual HIL-SERL buffer reload and video."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

import cv2
import gymnasium as gym
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for name in ('serl_robot_infra','serl_launcher'):
    sys.path.insert(0,str(ROOT/name))
from luoshi_env.right_pipeline import episode_rows, verify_episode_commit, file_hash, buffer_counts
from usb_insertion.recording import atomic_json, read_steps


def require(condition,message):
    if not condition:
        raise ValueError(message)


def replay_check(buffers):
    from serl_launcher.data.data_store import MemoryEfficientReplayBufferDataStore
    spaces = gym.spaces.Dict(dict(state=gym.spaces.Box(-np.inf,np.inf,(1,23),np.float32),
        wrist=gym.spaces.Box(0,255,(1,128,128,3),np.uint8),scene=gym.spaces.Box(0,255,(1,128,128,3),np.uint8)))
    result = {}
    for name,rows in buffers.items():
        if not rows:
            result[name] = dict(transitions=0,checked=True)
            continue
        store = MemoryEfficientReplayBufferDataStore(spaces,gym.spaces.Box(-1,1,(6,),np.float32),
            capacity=2*len(rows)+4,image_keys=('wrist','scene'))
        indexes = []
        for row in rows:
            store.insert(row)
            indexes.append(store._insert_index-1)
        # This repository's efficient replay does not implement sample(indx=).
        # Supply deterministic index draws so its real public sampler exercises
        # every stored transition, including isolated correction boundaries.
        class EveryRecordedIndex:
            def integers(self, high, size=None):
                require(size==len(indexes),'Replay marked a recorded transition unsampleable')
                return np.array(indexes)
        store._np_random = EveryRecordedIndex()
        restored = store.sample(batch_size=len(rows),pack_obs_and_next_obs=False)
        for key in ('actions','masks','rewards','dones'):
            np.testing.assert_array_equal(restored[key],np.array([r[key] for r in rows]))
        for kind in ('observations','next_observations'):
            for key in ('state','wrist','scene'):
                np.testing.assert_array_equal(restored[kind][key],np.stack([r[kind][key] for r in rows]))
        result[name] = dict(transitions=len(rows),checked=True,actual_hil_serl_buffer='MemoryEfficientReplayBufferDataStore',
                            next_images_preserved=True)
    return result


def verify_recorded_data(root):
    """Check persisted observations/actions only, without claiming robot cleanup."""
    session,final,rows = episode_rows(root/'episode')
    require(bool(rows), 'No committed transitions to verify')
    records = list(read_steps(root/'episode'))
    feedback = {r['sequence']:r for r in json.loads((root/'robot/feedback.json').read_text())}
    submitted = {r['sequence']:r for r in json.loads((root/'robot/submitted.json').read_text())}
    checked_files = {}
    def frame(path):
        if path not in checked_files:
            checked_files[path] = file_hash(root/path)
        with np.load(root/path,allow_pickle=False) as data:
            return data['rgb']
    for arrays,meta in records:
        command = meta['command']
        original = submitted[command['sequence']]
        require(all(command[k]==v for k,v in original.items()),'Journal command differs from robot-process submission')
        for prefix,timing in [('obs_',meta['observation_timing']),('next_',meta['timing'])]:
            actual = feedback[timing['robot']['sequence']]
            for key in ('tcp','q','dq','host_received_monotonic_ns'):
                require(actual[key]==timing['robot'][key],'Robot reference differs from raw feedback')
            tcp = np.asarray(actual['tcp']).reshape(4,4)
            expected_state = np.r_[actual['q'], actual['dq'], tcp[:3,3], tcp[:3,:2].ravel()].astype(np.float32)[None]
            np.testing.assert_array_equal(arrays[prefix+'state'], expected_state)
            if prefix == 'next_':
                applied = actual.get('applied')
                require(applied is not None and all(command[k] == v for k,v in applied.items()),
                        'Journal receipt differs from post-dispatch robot feedback')
            for name,source in [('wrist','right_wrist'),('scene','scene')]:
                image = frame(timing['cameras'][source]['file'])
                expected = cv2.resize(image,(128,128),interpolation=cv2.INTER_AREA)[None]
                np.testing.assert_array_equal(arrays[prefix+name],expected)
    return session,final,rows,records,checked_files


def verify(root):
    result = verify_recorded_data(root)
    robot_report = json.loads((root/'robot/report.json').read_text())
    require(robot_report['cleanup_confirmed'],'Robot cleanup not confirmed')
    return result


def render(root,output,session,records):
    executable = shutil.which('ffmpeg')
    require(executable is not None,'ffmpeg is required')
    command = [executable,'-v','error','-f','rawvideo','-pix_fmt','bgr24','-s','1504x660',
               '-r','20','-i','-','-an','-c:v','libx264','-preset','fast','-crf','23',
               '-pix_fmt','yuv420p','-movflags','+faststart',str(output/'pipeline.mp4')]
    with (output/'ffmpeg.log').open('w') as log:
        process = subprocess.Popen(command,stdin=subprocess.PIPE,stderr=log)
        try:
            for index,(_,meta) in enumerate(records):
                canvas=np.full((660,1504,3),24,np.uint8)
                def label(text,x,y,scale=.7,color=(230,230,230)):
                    cv2.putText(canvas,text,(x,y),cv2.FONT_HERSHEY_SIMPLEX,scale,color,1,cv2.LINE_AA)
                label(f'{session["backend"].upper()} | INPUT: {session["input_origin"]} | POLICY: ZERO HOLD STUB',16,30,.75)
                label('D405 mounted LEFT; authorized wrist visual input',12,62)
                label('ZED Mini / fixed global / left RGB image',670,62)
                for source,x,width in [('right_wrist',0,640),('scene',650,854)]:
                    with np.load(root/meta['observation_timing']['cameras'][source]['file'],allow_pickle=False) as data:
                        image=cv2.cvtColor(data['rgb'],cv2.COLOR_RGB2BGR)
                    canvas[80:560,x:x+width]=cv2.resize(image,(width,480))
                c=meta['command']
                color=(100,220,100) if c['source']=='policy' else (0,180,255)
                label(f'step {index} | source {c["source"]} | takeover {c["takeover_id"]} | epoch {c["epoch"]}',12,590,.8,color)
                label('action: '+str(np.round(c['action'],3).tolist()),12,620)
                label(f'sent_to_robot={c["sent_to_robot"]} | terminal labels are {session["input_origin"]}',12,648,.65)
                if index==len(records)//3:
                    cv2.imwrite(str(output/'pipeline.png'),canvas)
                process.stdin.write(canvas.tobytes())
        finally:
            process.stdin.close()
            code=process.wait(timeout=60)
        require(code==0,'ffmpeg failed')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--buffers',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--allow-diagnostic',action='store_true')
    args=parser.parse_args()
    if args.output.resolve()==ROOT/'xcore' or ROOT/'xcore' in args.output.resolve().parents:
        parser.error('Output must be outside xcore')
    args.output.mkdir(parents=True,exist_ok=False)
    try:
        session,final,rows,records,hashes=verify(args.run)
        manifest,buffers=verify_episode_commit(args.run/'episode',args.buffers,
                                               allow_diagnostic=args.allow_diagnostic)
        checks=replay_check(buffers)
        render(args.run,args.output,session,records)
        report=dict(status='passed',run=str(args.run.resolve()),backend=session['backend'],
            input_origin=session['input_origin'],outcome=final['outcome'],episode_transitions=len(rows),
            effective_outcome=manifest['final']['outcome'], reviews=manifest.get('reviews',[]),
            episode_commit_verified=True, buffer_counts=buffer_counts(args.buffers),
            takeover_ids=sorted({r['infos']['takeover_id'] for r in rows if r['infos']['takeover_id']>0}),
            raw_camera_references_checked=len(hashes),raw_commands_and_feedback_checked=True,
            hil_serl_reload=checks,d405_physical_mount='left_arm',exposure_synchronized=False,
            task_training_eligible=False)
        atomic_json(args.output/'referenced-camera-sha256.json',hashes)
    except Exception as exc:
        atomic_json(args.output/'verification.json',dict(status='failed',error=f'{type(exc).__name__}: {exc}'))
        raise
    atomic_json(args.output/'verification.json',report)
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
