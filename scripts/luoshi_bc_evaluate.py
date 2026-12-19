#!/usr/bin/env python3
"""Offline BC metrics, visual ablations, linear baselines and deployment parity."""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from luoshi_env.bc_evaluation import evaluate, predict_records, prediction_metrics
from luoshi_env.episodes import file_hash, read_buffers
from luoshi_env.model_inputs import state_indices, history_records
from luoshi_env.policies import CheckpointPolicy
from usb_insertion.recording import atomic_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--buffers', type=Path, required=True)
    parser.add_argument('--split', type=Path, required=True)
    parser.add_argument('--partition', choices=('validation', 'test'), default='validation')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=64)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('Positive batch size required')
    split = json.loads(args.split.read_text())
    metadata = json.loads((args.checkpoint/'metadata.json').read_text())
    if metadata.get('training_data', {}).get('frozen_split') != split:
        raise ValueError('Evaluation split differs from checkpoint training split')
    train_ids = set(split['training_episode_ids'])
    evaluation_ids = set(split[args.partition+'_episode_ids'])
    if train_ids & evaluation_ids:
        raise ValueError('Evaluation data overlap')
    selected = train_ids | evaluation_ids
    for eid in selected:
        if file_hash(args.buffers/'commits'/f'{eid}.json') != split['commit_sha256'][eid]:
            raise ValueError('Evaluation commit changed: '+eid)
    data = read_buffers(args.buffers, episode_ids=selected)
    from luoshi_env.training_ranges import load_ranges, apply_buffers
    ranges = load_ranges(args.buffers, metadata.get('training_data', {}).get('training_ranges', {}))
    data = apply_buffers(data, ranges)
    train = [r for r in data['demo_buffer'] if r['infos']['episode_id'] in train_ids]
    rows = [r for r in data['demo_buffer'] if r['infos']['episode_id'] in evaluation_ids]
    from luoshi_env.model_cameras import policy_image_keys
    image_keys = policy_image_keys(metadata['contract'], metadata['model'])
    raw_rows = rows
    rows = history_records(rows,metadata['model'].get('inputs',{}).get('visual_history',1),
                           image_keys)
    if {r['infos']['episode_id'] for r in rows} != evaluation_ids:
        raise ValueError('Evaluation episode has no successful demo')
    args.output.mkdir(parents=True, exist_ok=False)
    policy = CheckpointPolicy(args.checkpoint, metadata['contract'])
    policy.warmup()
    predictions = predict_records(policy.agent, rows, args.batch_size)
    report = dict(checkpoint=str(args.checkpoint.resolve()), checkpoint_sha256=metadata['state_sha256'],
                  model=metadata['model'], partition=args.partition,
                  episode_ids=sorted(evaluation_ids), normal=prediction_metrics(rows, predictions),
                  hardware_connected=False, task_rollout_evaluated=False)
    # Baselines are fitted on training observations, never on evaluation labels.
    train_state = np.stack([r['observations']['state'][0] for r in train])
    eval_state = np.stack([r['observations']['state'][0] for r in rows])
    target = np.stack([r['actions'] for r in train])
    size = train_state.shape[-1]
    report['baselines'] = {'zero':prediction_metrics(rows, np.zeros_like(predictions))}
    for name, indices in [('dq_linear',[i for i in range(size) if 7 <= i % 23 < 14]),
                          ('state_no_dq_linear',state_indices(size,'no-dq'))]:
        x = np.c_[train_state[:,indices], np.ones(len(train))].astype(np.float64)
        y = np.c_[eval_state[:,indices], np.ones(len(rows))].astype(np.float64)
        weights = np.linalg.lstsq(x,target,rcond=None)[0]
        report['baselines'][name] = prediction_metrics(rows,np.clip(y@weights,-1,1))
        np.savez(args.output/(name+'.npz'),weights=weights,indices=indices)
    experiments = [('shuffle_'+k,(k,)) for k in image_keys] + ([('shuffle_both',image_keys)] if len(image_keys)>1 else [])
    ablations = {}
    for name, keys in experiments:
        trials=[]
        for seed in (101,102,103):
            order=np.random.default_rng(seed).permutation(len(rows))
            changed=[dict(row,observations={**row['observations'],
                        **{k:rows[j]['observations'][k] for k in keys}}) for row,j in zip(rows,order)]
            altered=predict_records(policy.agent,changed,args.batch_size)
            trials.append(dict(seed=seed,metrics=prediction_metrics(rows,altered),
                               mean_abs_action_change=float(np.mean(np.abs(altered-predictions)))))
        ablations[name]=trials
    dq_indices=[i for i in range(size) if 7 <= i % 23 < 14]
    changed=[]
    for row in rows:
        state=row['observations']['state'].copy();state[...,dq_indices]=0
        changed.append(dict(row,observations=dict(row['observations'],state=state)))
    altered=predict_records(policy.agent,changed,args.batch_size)
    ablations['zero_dq']=dict(metrics=prediction_metrics(rows,altered),
                             max_abs_action_change=float(np.max(np.abs(altered-predictions))))
    report['ablations']=ablations
    if metadata['model'].get('inputs',{}).get('visual_history',1)>1:
        changed=[dict(row,observations={**row['observations'],**{
            k:np.repeat(row['observations'][k][-1:],row['observations'][k].shape[0],axis=0)
            for k in image_keys}}) for row in rows]
        collapsed=predict_records(policy.agent,changed,args.batch_size)
        ablations['repeat_current_frame']=dict(metrics=prediction_metrics(rows,collapsed),
            mean_abs_action_change=float(np.mean(np.abs(collapsed-predictions))))
    latencies=[];single=[]
    indices=np.linspace(0,len(rows)-1,min(100,len(rows)),dtype=int)
    for i in indices:
        began=time.perf_counter();single.append(policy.propose(rows[i]['observations']))
        latencies.append((time.perf_counter()-began)*1000)
    single=np.stack(single)
    report['deployment']=dict(single_vs_batched_max_abs=float(np.max(np.abs(single-predictions[indices]))),
        latency_ms=dict(zip(('p50','p95','max'),map(float,np.percentile(latencies,[50,95,100])))),
        valid_action_shape=single.shape[1:]==tuple(metadata['contract']['action_shape']))
    policy.history.frames.clear()
    policy.last_raw=policy.current_observation=None
    streamed=[];stream_ms=[]
    for row in raw_rows[:min(128,len(raw_rows))]:
        if row['infos']['episode_id'] != raw_rows[0]['infos']['episode_id']:
            break
        began=time.perf_counter()
        policy.observe(row['observations'])
        streamed.append(policy.propose(row['observations']))
        stream_ms.append((time.perf_counter()-began)*1000)
    stream_error=float(np.max(np.abs(np.stack(streamed)-predictions[:len(streamed)])))
    report['deployment']['causal_stream_vs_batch_max_abs']=stream_error
    report['deployment']['observe_and_propose_latency_ms']=dict(zip(('p50','p95','max'),
        map(float,np.percentile(stream_ms,[50,95,100]))))
    if stream_error > .01:
        raise ValueError('Sequential deployment differs materially from offline prediction')
    np.savez_compressed(args.output/'predictions.npz',predictions=predictions,
                        targets=np.stack([r['actions'] for r in rows]),
                        episode_ids=np.asarray([r['infos']['episode_id'] for r in rows]),
                        step=np.asarray([r['infos']['step'] for r in rows]))
    atomic_json(args.output/'report.json',report)
    print(json.dumps({k:report[k] for k in ('checkpoint','partition','deployment')},indent=2),flush=True)


if __name__ == '__main__':
    main()
