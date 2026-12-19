#!/usr/bin/env python3
"""Train the upstream visual classifier on human-reviewed insertion-state ranges.

Does not infer state labels from y/f, overwrite rewards, or activate robot reward.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
for package in ('serl_robot_infra','serl_launcher'):
    sys.path.insert(0,str(ROOT/package))
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--annotations',type=Path,required=True)
    p.add_argument('--buffers',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--image-keys',nargs='+',help='Classifier camera subset; default all recording cameras')
    p.add_argument('--input-size',type=int,choices=(128,224),default=128,help='224 regenerates aligned original RGB; offline experiment only')
    p.add_argument('--updates',type=int,default=500,help='Total optimizer step target, including resumed steps')
    p.add_argument('--resume',type=Path,help='Restore classifier parameters AND optimizer from a checkpoint')
    p.add_argument('--previous-run',type=Path,help='Frozen training run containing the resume checkpoint')
    p.add_argument('--eval-period',type=int,default=50)
    p.add_argument('--checkpoint-period',type=int,default=1000)
    p.add_argument('--batch-size',type=int,default=32)
    p.add_argument('--seed',type=int,default=44)
    p.add_argument('--threshold',type=float,default=.85,help='Insertion success requires p strictly greater than this threshold')
    p.add_argument('--negative-source',choices=('explicit','complement-confirmed'),default='explicit',
                   help='complement-confirmed: user confirms insertion ranges are exhaustive; every other frame is negative')
    p.add_argument('--hard-negative-window',type=int,default=0,help='Recorded steps before each insertion interval')
    p.add_argument('--hard-negative-fraction',type=float,default=0.,help='Fraction of negative half-batch drawn from pre-insertion windows')
    p.add_argument('--selection', choices=('validation_bce','final'), default='validation_bce',
                   help='final uses a predeclared update budget; test never selects checkpoints')
    p.add_argument('--validation-episodes',type=int)
    p.add_argument('--test-episodes',type=int)
    p.add_argument('--split',type=Path,help='Frozen episode groups and commit hashes; disables random splitting')
    p.add_argument('--prepare-only',action='store_true',help='Freeze labels and split without loading images or training')
    args=p.parse_args()
    if args.updates<1 or args.batch_size<2 or args.batch_size%2:p.error('Require positive updates and even batch size')
    if args.validation_episodes == 0 and args.selection != 'final':p.error('No validation requires --selection final')
    if args.split and (args.validation_episodes is not None or args.test_episodes is not None):
        p.error('--split cannot be combined with episode count options')
    if args.eval_period<1 or args.checkpoint_period<1:p.error('Periods must be positive')
    if bool(args.resume)!=bool(args.previous_run):p.error('Use --resume and --previous-run together')
    from luoshi_env.visual_reward import validate_ranges, classifier_split, InsertionRewardGate, complete_insertion_ranges
    InsertionRewardGate(threshold=args.threshold)
    from luoshi_env.episodes import file_hash
    from luoshi_env.training_ranges import load_ranges, apply_label_ranges
    previous = (json.loads((args.previous_run/'dataset.json').read_text()) if args.resume else None)
    training_ranges = load_ranges(args.buffers, previous.get('training_ranges', {}) if previous is not None else None)
    from usb_insertion.recording import atomic_json
    import numpy as np
    from luoshi_env.visual_reward_sampling import sampling_config,negative_pools,sample_balanced
    sampler=sampling_config(args.hard_negative_window,args.hard_negative_fraction)
    entries=[];seen=set();hashes={};contract=None;source_annotations={};commit_hashes={}
    for path in sorted(args.annotations.glob('*.json')):
        annotation_bytes=path.read_bytes()
        entry=json.loads(annotation_bytes)
        if entry.get('schema')!='luoshi-visual-stage-labels-v1':raise ValueError('Unknown annotation schema')
        eid=entry['episode_id']
        if eid in seen:raise ValueError('Duplicate annotated episode')
        seen.add(eid)
        marker=args.buffers/'commits'/(eid+'.json')
        if file_hash(marker)!=entry['commit_sha256']:raise ValueError('Reviewed commit changed')
        m=json.loads(marker.read_text());run=Path(entry['run'])
        if (run/'episode').resolve()!=Path(m['episode_path']).resolve():raise ValueError('Annotation run differs from committed episode')
        session=json.loads((run/'episode/session.json').read_text())
        if contract is not None and contract!=session['contract']:raise ValueError('Mixed visual contracts')
        contract=session['contract']
        validate_ranges(entry['ranges'],m['final']['steps'])
        confirmed_negative = (entry.get('inserted_intervals_complete') is True
                              and entry.get('no_insertions') is True)
        if confirmed_negative and entry['ranges']:
            raise ValueError('No-insertion declaration conflicts with nonempty ranges')
        if not entry['ranges'] and not confirmed_negative:continue
        source_annotations[path.name]=annotation_bytes
        hashes[str(path.resolve())]=hashlib.sha256(annotation_bytes).hexdigest()
        commit_hashes[eid]=entry['commit_sha256']
        entry=dict(entry,steps=m['final']['steps'])
        if confirmed_negative:
            entry['ranges']=[dict(start=0,end=entry['steps'],label='not_inserted')]
        if args.negative_source=='complement-confirmed':
            if entry.get('inserted_intervals_complete') is not True:
                raise ValueError('Complement negatives require explicitly complete insertion annotations')
            entry['ranges']=complete_insertion_ranges(entry['ranges'],entry['steps'])
        entry['ranges']=apply_label_ranges(eid,entry['ranges'],training_ranges)
        entries.append(entry)
    from luoshi_env.reward_inference import classifier_image_keys
    keys=classifier_image_keys(contract,args.image_keys)
    from luoshi_env.classifier_images import classifier_input_spec,raw_observation
    input_spec=classifier_input_spec(contract,keys,args.input_size)
    fixed_split = None
    if args.split:
        from luoshi_env.classifier_split import frozen_classifier_split
        fixed_split = json.loads(args.split.read_text())
        groups = frozen_classifier_split(entries, fixed_split)
    else:
        groups=classifier_split(entries,args.seed,validation_episodes=args.validation_episodes,
                                test_episodes=args.test_episodes)
    if 'validation' not in groups and args.selection != 'final':
        p.error('No validation requires --selection final')
    def counts(episodes):
        positive=sum(r['end']-r['start'] for e in episodes for r in e['ranges'] if r['label']=='inserted')
        total=sum(r['end']-r['start'] for e in episodes for r in e['ranges'])
        return dict(episodes=len(episodes),positive_frames=positive,negative_frames=total-positive,total_frames=total)
    manifest=dict(schema='luoshi-visual-reward-split-v2',annotation_sha256=hashes,training_sampling=sampler,
        commit_sha256=commit_hashes,negative_source=args.negative_source,seed=args.seed,training_ranges=training_ranges,
        selection=args.selection,groups={k:[e['episode_id'] for e in v] for k,v in groups.items()},
        counts={k:counts(v) for k,v in groups.items()},
        effective_ranges={e['episode_id']:e['ranges'] for e in entries},
        contract=contract,image_keys=list(keys),visual_history=1,classifier_input=input_spec,
        labels={'0':'not successfully inserted','1':'visually inserted'},task='insertion_only',
        reward_rule=dict(comparison='>',threshold=args.threshold,terminal_on_success=True),
        frame_sampling='all_frames' if args.negative_source=='complement-confirmed' else 'max_30_per_interval',
        physical_contact_or_electrical_truth=False,independent_test_set='test' in groups)
    resume_metadata={}
    if args.resume:
        from luoshi_env.visual_reward_training import check_resume_contract
        if args.resume.resolve().parent != (args.previous_run/'checkpoints').resolve():
            raise ValueError('Resume checkpoint must belong to previous-run')
        previous=json.loads((args.previous_run/'dataset.json').read_text())
        resume_metadata=json.loads((args.resume/'metadata.json').read_text())
        check_resume_contract(manifest,previous,resume_metadata,args.batch_size)
        if args.updates<=resume_metadata['step']:raise ValueError('Target updates must exceed resumed step')
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/'annotations').mkdir()
    for name,content in source_annotations.items():
        (args.output/'annotations'/name).write_bytes(content)
    atomic_json(args.output/'dataset.json',manifest)
    if fixed_split is not None:
        atomic_json(args.output/'fixed-split.json',fixed_split)
    atomic_json(args.output/'training-config.json',dict(
        target_updates=args.updates,batch_size=args.batch_size,seed=args.seed,
        eval_period=args.eval_period,checkpoint_period=args.checkpoint_period,
        resume=str(args.resume.resolve()) if args.resume else None,
        previous_run=str(args.previous_run.resolve()) if args.previous_run else None,
        start_step=resume_metadata.get('step',0),learning_rate=1e-4,
        threshold=args.threshold,image_keys=list(keys),classifier_input=input_spec,training_sampling=sampler,selection=args.selection,test_used_for_selection=False))
    if args.prepare_only:
        atomic_json(args.output/'report.json',dict(status='prepared',training_started=False,
            counts=manifest['counts'],image_keys=manifest['image_keys'],negative_source=args.negative_source))
        print(json.dumps(manifest['counts'],ensure_ascii=False),flush=True)
        return

    from serl_launcher.utils.tensorflow_utils import configure_tensorflow_cpu
    configure_tensorflow_cpu()
    import jax,jax.numpy as jnp,optax
    from flax import serialization
    from serl_launcher.networks.reward_classifier import create_classifier
    from serl_launcher.vision.data_augmentations import batched_random_crop
    from serl_launcher.utils.offline_training import save_snapshot,restore_snapshot,parameter_delta,tree_equal
    rng=np.random.default_rng(args.seed)
    data={};frame_indices={}
    raw_provenance = (args.output/'raw-provenance.jsonl').open('x') if args.input_size!=128 else None
    for group,episodes in groups.items():
        pictures={k:[] for k in keys};labels=[];ids=[];steps=[]
        for entry in episodes:
            marker=json.loads((args.buffers/'commits'/(entry['episode_id']+'.json')).read_text())
            for interval in entry['ranges']:
                # Complement mode uses every frame; balanced minibatches prevent negative dominance.
                indices=(range(interval['start'],interval['end']) if args.negative_source=='complement-confirmed' else
                         np.linspace(interval['start'],interval['end']-1,min(30,interval['end']-interval['start']),dtype=int))
                for i in indices:
                    path=Path(entry['run'])/'episode'/f'step-{i:06d}.npz'
                    if file_hash(path)!=marker['raw_steps_sha256'][path.name]:raise ValueError('Annotated step changed')
                    with np.load(path,allow_pickle=False) as frame:
                        if args.input_size == 128:
                            for key in keys:pictures[key].append(frame['obs_'+key])
                        else:
                            raw_images,evidence=raw_observation(entry['run'],frame,contract,keys,args.input_size)
                            for key in keys:pictures[key].append(raw_images[key])
                            raw_provenance.write(json.dumps(dict(episode_id=entry['episode_id'],step=i,cameras=evidence))+'\n')
                    labels.append(float(interval['label']=='inserted'));ids.append(entry['episode_id']);steps.append(int(i))
            print('Loaded',group,entry['episode_id'],len(labels),'frames so far',flush=True)
        data[group]=(dict((k,np.stack(v)) for k,v in pictures.items()),np.array(labels,np.float32),ids)
        frame_indices[group]=steps
    if raw_provenance is not None:raw_provenance.close()
    observations,labels,_=data['train']
    state=create_classifier(jax.random.PRNGKey(args.seed),{k:v[0] for k,v in observations.items()},list(keys))
    if args.resume:
        state,resume_metadata=restore_snapshot(args.resume,state)
    initial=state.params
    @jax.jit
    def update(state,obs,target,key):
        key,drop=jax.random.split(key)
        obs={k:batched_random_crop(v,jax.random.fold_in(key,i),padding=4,num_batch_dims=2) for i,(k,v) in enumerate(obs.items())}
        def loss(params):
            logits=state.apply_fn({'params':params},obs,train=True,rngs={'dropout':drop}).reshape(-1)
            return optax.sigmoid_binary_cross_entropy(logits,target).mean()
        value,grad=jax.value_and_grad(loss)(state.params)
        return state.apply_gradients(grads=grad),value
    @jax.jit
    def infer(params,obs):
        return jax.nn.sigmoid(state.apply_fn({'params':params},obs,train=False)).reshape(-1)
    def probabilities(group,params):
        images,target,_=data[group];values=[]
        for start in range(0,len(target),args.batch_size):
            idx=np.minimum(np.arange(start,start+args.batch_size),len(target)-1)
            values.extend(np.asarray(infer(params,{k:v[idx] for k,v in images.items()}))[:min(args.batch_size,len(target)-start)])
        return np.asarray(values)
    positive=np.flatnonzero(labels==1);negative=np.flatnonzero(labels==0)
    hard,ordinary=negative_pools(data['train'][2],frame_indices['train'],labels,manifest['effective_ranges'],args.hard_negative_window)
    # Fail before optimization if a requested stratum is empty. Separate RNG keeps training unchanged.
    sample_balanced(np.random.default_rng(0),positive,negative,hard,ordinary,args.batch_size,args.hard_negative_fraction)
    hard_mask=np.zeros(len(labels),dtype=bool);hard_mask[hard]=True
    sampling_report=dict(config=sampler,positive_pool=len(positive),negative_pool=len(negative),
        hard_negative_pool=len(hard),ordinary_negative_pool=len(ordinary),
        per_episode={eid:dict(hard=int(np.sum(hard_mask & (np.asarray(data['train'][2])==eid))))
                     for eid in dict.fromkeys(data['train'][2])},
        actual_positive_draws=0,actual_hard_negative_draws=0,actual_ordinary_negative_draws=0,
        evaluation_sampling='all_frames_unchanged')
    atomic_json(args.output/'sampling-report.json',sampling_report)
    from luoshi_env.visual_reward_training import sampling_streams,binary_metrics,plot_curve
    from luoshi_env.reward_inference import sequence_metrics
    start_step=int(state.step)
    rng,key,rng_restore=sampling_streams(args.seed,start_step,positive,negative,args.batch_size,resume_metadata)
    best=resume_metadata.get('validation_bce',float('inf'))
    saved=args.resume.resolve() if args.resume else None
    if args.resume and args.selection == 'validation_bce':
        from luoshi_env.visual_reward_training import best_prior_checkpoint
        saved,best=best_prior_checkpoint(args.previous_run,args.resume,resume_metadata)
    records=[]
    if args.previous_run:
        history=args.previous_run/'curve-history.json'
        records=(json.loads(history.read_text()) if history.exists() else
                 [json.loads(line) for line in (args.previous_run/'metrics.jsonl').read_text().splitlines()])
        records=[r for r in records if r['step']<=start_step]
    monitor_rng=np.random.default_rng(args.seed+991)
    monitor_idx=np.r_[monitor_rng.choice(positive,512),monitor_rng.choice(negative,512)]
    def snapshot(value):
        return save_snapshot(args.output/'checkpoints',state,dict(kind='visual-inserted-classifier',
            image_keys=list(keys),contract=contract,classifier_input=input_spec,validation_bce=value,seed=args.seed,visual_reward_active=False,
            task='insertion_only',reward_threshold=args.threshold,reward_comparison='>',
            batch_size=args.batch_size,training_sampling=sampler,numpy_rng_state=rng.bit_generator.state,
            jax_rng_key=np.asarray(key).tolist()))
    atomic_json(args.output/'progress.json',dict(phase='optimizing',step=start_step,target=args.updates,rng_restore=rng_restore))
    print('Starting optimizer at',start_step,'target',args.updates,'RNG:',rng_restore,flush=True)
    loss_window=[]
    with (args.output/'metrics.jsonl').open('x') as log:
        for step in range(start_step+1,args.updates+1):
            idx=sample_balanced(rng,positive,negative,hard,ordinary,args.batch_size,args.hard_negative_fraction)
            sampling_report['actual_positive_draws']+=args.batch_size//2
            nh=int(hard_mask[idx[args.batch_size//2:]].sum())
            sampling_report['actual_hard_negative_draws']+=nh
            sampling_report['actual_ordinary_negative_draws']+=args.batch_size//2-nh
            key,sub=jax.random.split(key);state,loss=update(state,{k:v[idx] for k,v in observations.items()},labels[idx],sub)
            if not np.isfinite(float(loss)):raise FloatingPointError('Classifier loss is nonfinite')
            loss_window.append(float(loss))
            if step%50==0:
                atomic_json(args.output/'progress.json',dict(phase='optimizing',step=step,target=args.updates))
            # Checkpoint boundaries also evaluate so each snapshot has a matching score.
            if step%args.eval_period==0 or step%args.checkpoint_period==0 or step==args.updates:
                val=None;vm={};sequences=[]
                if 'validation' in data:
                    prob=np.clip(probabilities('validation',state.params),1e-7,1-1e-7);truth=data['validation'][1]
                    val=float(np.mean(-truth*np.log(prob)-(1-truth)*np.log(1-prob)))
                    vm=binary_metrics(prob,truth,args.threshold)
                    vm_ids=np.asarray(data['validation'][2]);sequences=[sequence_metrics(prob[vm_ids==eid],truth[vm_ids==eid]==1)
                        for eid in dict.fromkeys(data['validation'][2])]
                mp=[]
                for begin in range(0,len(monitor_idx),args.batch_size):
                    idx_m=monitor_idx[begin:begin+args.batch_size]
                    mp.extend(np.asarray(infer(state.params,{k:v[idx_m] for k,v in observations.items()})))
                mp=np.clip(np.asarray(mp),1e-7,1-1e-7);mt=labels[monitor_idx]
                row=dict(step=step,train_bce=float(loss),train_window_bce=float(np.mean(loss_window)),
                    train_monitor_bce=float(np.mean(-mt*np.log(mp)-(1-mt)*np.log(1-mp))),validation_bce=val,
                    **{'validation_'+k:v for k,v in vm.items()},
                    validation_false_first_episodes=sum(x['false_first_trigger'] for x in sequences),
                    validation_missed_positive_episodes=sum(x['positive_episode'] and x['first_trigger'] is None for x in sequences))
                atomic_json(args.output/'sampling-report.json',sampling_report)
                log.write(json.dumps(row)+'\n');log.flush();records.append(row);loss_window=[]
                print('visual classifier',step,'validation_bce',val,flush=True)
                improved=val is not None and val<best
                if improved or args.selection == 'final' or step%args.checkpoint_period==0 or step==args.updates:
                    latest=snapshot(val)
                    atomic_json(args.output/'latest.json',dict(checkpoint=str(latest.resolve()),step=step))
                    if improved and args.selection == 'validation_bce':best=val;saved=latest
                    if args.selection == 'final':saved=latest;best=val
                atomic_json(args.output/('best.json' if args.selection == 'validation_bce' else 'selected.json'),
                    dict(checkpoint=str(saved.resolve()),validation_bce=best,selection=args.selection))
                atomic_json(args.output/'curve-history.json',records)
                plot_curve(records,args.output/'training-curve.png')
    restored,_=restore_snapshot(saved,state)
    valp=probabilities('validation',restored.params) if 'validation' in data else None
    truth=data['validation'][1] if 'validation' in data else None
    def threshold_for(prob,truth):
        candidates=np.linspace(.501,.999,500)
        valid=[float(t) for t in candidates if not np.any(prob[truth==0]>t)]
        return valid[0] if valid else None
    suggested_threshold=threshold_for(valp,truth) if valp is not None else None
    def metrics(prob,truth,t):
        if t is None:return {'threshold_found':False}
        return binary_metrics(prob,truth,t)
    testp=probabilities('test',restored.params) if 'test' in data else None
    test=(metrics(testp,data['test'][1],args.threshold)
          if 'test' in data else None)
    validation=metrics(valp,truth,args.threshold) if valp is not None else None
    sequence_reports={}
    for group in ('validation','test'):
        if group not in data:continue
        gp=valp if group=='validation' else testp
        gids=np.asarray(data[group][2]);gt=data[group][1]
        sequence_reports[group]=[dict(episode_id=eid,**sequence_metrics(gp[gids==eid],gt[gids==eid]==1))
                                 for eid in dict.fromkeys(data[group][2])]
        atomic_json(args.output/(group+'-sequence-metrics.json'),sequence_reports[group])
    import time
    sample_one={k:v[:1] for k,v in data['validation' if 'validation' in data else 'train'][0].items()}
    np.asarray(infer(restored.params,sample_one))
    timings=[]
    for _ in range(100):
        started=time.perf_counter();np.asarray(infer(restored.params,sample_one));timings.append((time.perf_counter()-started)*1000)
    atomic_json(args.output/'inference-timing.json',dict(batch_size=1,warm_calls=100,median_ms=float(np.median(timings)),p95_ms=float(np.percentile(timings,95)),includes_preprocess=False))
    if valp is not None:
        atomic_json(args.output/'validation-predictions.json',dict(checkpoint=str(saved.resolve()),
            threshold=args.threshold,comparison='>',rows=[
                dict(episode_id=eid,step=step,label=int(label),probability=float(prob))
                for eid,step,label,prob in zip(data['validation'][2],frame_indices['validation'],truth,valp)]))
    if 'test' in data:
        from luoshi_env.classifier_evaluation import export_test_errors
        test_images,test_labels,test_ids=data['test']
        export_test_errors(args.output/'test-evaluation', testp,
            test_labels,test_ids,frame_indices['test'],test_images,args.threshold,
            checkpoint=str(saved.resolve()),runs={e['episode_id']:e['run'] for e in groups['test']})
    # Verify exact serialization of the selected model, not just a readable directory.
    again,_=restore_snapshot(saved,restored)
    if not tree_equal(again,restored):raise AssertionError('Classifier checkpoint restore mismatch')
    atomic_json(args.output/'report.json',dict(status='passed',best_checkpoint=str(saved.resolve()),
        selection=args.selection,selected_checkpoint=str(saved.resolve()),selected_validation_bce=best,task='insertion_only',reward_threshold=args.threshold,
        reward_comparison='>',suggested_validation_threshold=suggested_threshold,
        validation=validation,test=test,independent_test_set='test' in data,
        dataset_counts=manifest['counts'],image_keys=list(keys),classifier_input=input_spec,negative_source=args.negative_source,
        parameter_change=parameter_delta(initial,restored.params),restore_verified=True,
        start_step=start_step,completed_step=int(state.step),additional_updates=int(state.step)-start_step,
        last_checkpoint=str(latest.resolve()),rng_restore=rng_restore,
        visual_reward_active=False,task_rollout_evaluated=False,
        note='Pilot physical-state classifier. Insertion-only whole-episode shadow validation is required before reward activation. The configured threshold is never silently replaced by calibration.'))
    atomic_json(args.output/'progress.json',dict(phase='completed',step=int(state.step),target=args.updates))

if __name__=='__main__':main()
