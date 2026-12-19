#!/usr/bin/env python3
"""Replay recorded commands to recover exact 1 kHz measured-state history sidecars."""

import argparse
import json
from pathlib import Path
import os

import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--splits',default='train,validation')
    p.add_argument('--shards',type=int,default=8)
    p.add_argument('--shard',type=int,default=0)
    p.add_argument('--finalize',action='store_true')
    p.add_argument('--hard-negatives',action='store_true',help='Record real substep observations at 198/199 ms hold, training only.')
    a=p.parse_args()
    from nubelax_sim.episode_data import sha256,write_json,atomic_write
    source=a.source.resolve(); data=json.loads((source/'manifest.json').read_text())
    labels=json.loads((source/'classifier_manifest.json').read_text())
    records={r['episode_id']:r for r in data['episodes']}
    selected=[(split,e) for split in a.splits.split(',') for e in labels['splits'][split]]
    if a.hard_negatives:
        selected=[(split,e) for split,e in selected if split=='train' and records[e['episode_id']]['succeed']]
    a.output.mkdir(parents=True,exist_ok=True)
    (a.output/'history').mkdir(exist_ok=True)
    if a.finalize:
        rows=[]
        for i in range(a.shards):
            r=json.loads((a.output/f'shard-{i}.json').read_text())
            if r['status']!='passed' or r['source_sha256']!=sha256(source/'classifier_manifest.json'):
                raise ValueError('Missing or incompatible history replay shard')
            rows.extend(r['entries'])
        by_id={r['entry']['episode_id']:r for r in rows}
        if len(by_id)!=len(selected):raise ValueError('Incomplete or duplicated replay coverage')
        splits={s:[] for s in ('train','validation','test')}
        out_records=[]
        output_entries = ([(split,e) for split in ('train','validation','test')
                           for e in labels['splits'][split]] if a.hard_negatives else selected)
        for split,e in output_entries:
            updated = by_id.get(e['episode_id'])
            entry = updated['entry'] if updated else dict(e,file=str(source/e['file']))
            splits[split].append(entry)
            out_records.append(dict(records[e['episode_id']],file=str(source/e['file'])))
        write_json(a.output/'classifier_manifest.json',{'splits':splits,'label_semantics':'unchanged same-observation full task succeed','history_source':'controller_1khz'})
        out=dict(data,episodes=out_records,source_classifier_manifest=str(source/'classifier_manifest.json'),history_source='controller_1khz')
        out['history_replay_shards'] = [
            {'file':str((a.output/f'shard-{i}.json').resolve()),
             'sha256':sha256(a.output/f'shard-{i}.json')} for i in range(a.shards)]
        write_json(a.output/'manifest.json',out)
        write_json(a.output/'seed_manifest.json',{'gate':[],'collection_attempts':[r['seed'] for r in out_records],'reserved_final_evaluation':[]})
        return
    os.environ['MUJOCO_GL']='egl'
    from nubelax_sim.insertion_env import NubelaXSimEnv
    from nubelax_sim.reward_history import ControllerStateHistory
    env=NubelaXSimEnv();env.physics.render_images=False
    history=ControllerStateHistory();env.physics.sensor_callback=history.record
    results=[]
    try:
        if env.config_sha256!=data['config_sha256']:raise ValueError('Replay task changed')
        for split,entry in selected[a.shard::a.shards]:
            boundary=[]
            if a.hard_negatives:
                def callback(force):
                    reason=env._substep(force)
                    hold=env.task.hold_elapsed
                    if reason=='running' and any(abs(hold-t)<1e-8 for t in (.198,.199)):
                        boundary.append({'state':history.sample(),
                                         'timestamp':int(round(env.physics.data.time*1e9)),
                                         'hold':hold,
                                         **{key:env.physics.render_camera(key,128,128)[None]
                                            for key in ('wrist_1','wrist_2')}})
                    return reason
                env.physics.substep_callback=callback
            path=source/entry['file'];record=records[entry['episode_id']]
            if sha256(path)!=record['sha256']:raise ValueError('Original episode hash mismatch')
            with np.load(path,allow_pickle=False) as saved:
                states=saved['obs_state'][:,0];times=saved['observation_timestamp_ns'];actions=saved['policy_actions']
                metadata=json.loads(str(saved['metadata_json']));infos=json.loads(str(saved['infos_json']))
            history.clear();obs,info=env.reset(seed=record['seed'],options=metadata.get('reset_options'))
            history.record(obs['state'][0],info['observation_timestamp_ns'])
            rows=[history.sample()];max_error=float(np.max(np.abs(obs['state'][0]-states[0])))
            if info['observation_timestamp_ns']!=times[0]:raise ValueError('Reset clock differs')
            for i,action in enumerate(actions):
                obs,_,terminated,truncated,info=env.step(action)
                error=float(np.max(np.abs(obs['state'][0]-states[i+1])));max_error=max(max_error,error)
                if (error>1e-7 or info['observation_timestamp_ns']!=times[i+1] or info['succeed']!=infos[i+1]['succeed'] or
                        info['termination_reason']!=infos[i+1]['termination_reason']):
                    raise ValueError(f'Replay diverged: {entry["episode_id"]} step {i}, state error {error}')
                rows.append(history.sample())
            if not (terminated or truncated):raise ValueError('Incomplete replay')
            dest=(a.output/'history'/f'{entry["episode_id"]}.npz').resolve()
            atomic_write(dest,lambda stream:np.savez_compressed(stream,state_history=np.asarray(rows,np.float32),
                         timestamps_ns=times,episode_sha256=np.asarray(record['sha256']),period_ns=np.asarray(50000000)))
            updated=dict(entry,file=str(path),state_history_file=str(dest),state_history_sha256=sha256(dest))
            if a.hard_negatives:
                if len(boundary)!=2:raise ValueError('Expected both real near-boundary negative states')
                neg_path=dest.with_name(dest.stem+'-negative.npz')
                arrays={key:np.stack([row[key] for row in boundary]) for key in ('state','wrist_1','wrist_2')}
                arrays.update(timestamps_ns=np.array([row['timestamp'] for row in boundary]),
                              hold_s=np.array([row['hold'] for row in boundary]),
                              episode_sha256=np.asarray(record['sha256']))
                atomic_write(neg_path,lambda stream:np.savez_compressed(stream,**arrays))
                updated.update(hard_negative_file=str(neg_path),hard_negative_sha256=sha256(neg_path))
            results.append({'split':split,'entry':updated,'max_state_error':max_error})
            print(f'shard={a.shard} episodes={len(results)} max_error={max_error}',flush=True)
        write_json(a.output/f'shard-{a.shard}.json',{'status':'passed','entries':results,'source_sha256':sha256(source/'classifier_manifest.json')})
    finally:env.close()


if __name__=='__main__':main()
