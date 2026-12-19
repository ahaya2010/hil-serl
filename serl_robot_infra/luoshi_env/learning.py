"""Episode-disjoint BC and demo/intervention replay SAC for the common contract."""
import fcntl
import json
from pathlib import Path
import time

import numpy as np

from .episodes import SCHEMA, digest, file_hash, read_buffers
from .policies import create_agent
from .training_ranges import load_ranges, apply_buffers
from usb_insertion.recording import atomic_json


def batch(records):
    from flax.core import freeze
    return freeze(dict(observations={k:np.stack([r['observations'][k] for r in records]) for k in records[0]['observations']},
        next_observations={k:np.stack([r['next_observations'][k] for r in records]) for k in records[0]['next_observations']},
        actions=np.stack([r['actions'] for r in records]),rewards=np.array([r['rewards'] for r in records],np.float32),
        masks=np.array([r['masks'] for r in records],np.float32),dones=np.array([r['dones'] for r in records],bool)))


def frozen_split(args):
    path = getattr(args, 'split', None)
    if path:
        spec = json.loads(path.read_text())
    elif args.resume or getattr(args, 'initialize_from', None):
        parent = args.resume or args.initialize_from
        spec = json.loads((parent/'metadata.json').read_text()).get('training_data', {}).get('frozen_split')
    else:
        return None
    if spec is None:
        return None
    if spec.get('schema') != 'luoshi-learning-split-v1':
        raise ValueError('Unknown learning split schema')
    groups = [spec[k] for k in ('training_episode_ids', 'validation_episode_ids', 'test_episode_ids')]
    if not all(groups) or any(len(g) != len(set(g)) for g in groups):
        raise ValueError('Require nonempty, unique train/validation/test groups')
    if any(set(groups[i]) & set(groups[j]) for i in range(3) for j in range(i)):
        raise ValueError('Train/validation/test episode overlap')
    if set().union(*map(set, groups)) != set(spec['commit_sha256']):
        raise ValueError('Split needs exact commit hashes for all selected episodes')
    return spec


def load_dataset(args, split_spec=None, correction_spec=None):
    """Read one committed snapshot while recorders/reviewers exclude writes."""
    with (args.buffers/'.writer.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        markers=sorted((args.buffers/'commits').glob('*.json'))
        if not markers:
            raise ValueError('No committed episodes')
        manifests=[json.loads(p.read_text()) for p in markers]
        hashes={p.name:file_hash(p) for p in markers}
        selected = None
        if split_spec:
            for eid, expected in split_spec['commit_sha256'].items():
                if hashes.get(eid+'.json') != expected:
                    raise ValueError('Frozen split commit changed or missing: '+eid)
            selected = set(split_spec['training_episode_ids'] + split_spec['validation_episode_ids'])
            if correction_spec:
                for entry in correction_spec['entries']:
                    if hashes.get(entry['episode_id']+'.json') != entry['commit_sha256']:
                        raise ValueError('Reviewed correction commit changed or missing')
                    if entry['decision'] == 'include':
                        selected.add(entry['episode_id'])
            manifests = [m for m in manifests if m['episode_id'] in selected]
            hashes = {k:v for k,v in hashes.items() if Path(k).stem in selected}
        data=read_buffers(args.buffers,allow_diagnostic=args.allow_synthetic,episode_ids=selected)
        data=apply_buffers(data, load_ranges(args.buffers, getattr(args, '_training_ranges', None)))
    return manifests,data,hashes


def train(args):
    if args.algorithm == 'sac' and not args.resume:
        raise ValueError('Fresh SAC uses scripts/luoshi_train_sac.py with NLL BC, shared encoder and CTA scheduling; this legacy generic entry only resumes old SAC runs')
    split_spec = frozen_split(args)
    from .corrections import review_spec, correction_rows, sample_bc
    initialize_from = getattr(args, 'initialize_from', None)
    if initialize_from and args.resume:
        raise ValueError('Choose optimizer resume or parameter initialization, not both')
    parent = args.resume or initialize_from
    restored_meta=json.loads((parent/'metadata.json').read_text()) if parent else None
    correction_path = getattr(args, 'corrections', None)
    correction_spec = review_spec(correction_path, split_spec) if correction_path else None
    fraction = getattr(args, 'correction_fraction', None)
    if args.resume:
        old = restored_meta.get('training_data', {}).get('correction_review')
        if correction_spec is not None and correction_spec != old:
            raise ValueError('Correction review cannot change on resume; use --initialize-from')
        correction_spec = old
        old_fraction = restored_meta.get('training_data', {}).get('correction_fraction', 0.)
        if fraction is not None and fraction != old_fraction:
            raise ValueError('Correction sampling cannot change on resume')
        fraction = old_fraction
    fraction = (.25 if correction_spec else 0.) if fraction is None else fraction
    if not np.isfinite(fraction) or not 0 <= fraction < 1 or bool(fraction) != bool(correction_spec):
        raise ValueError('Use a positive correction fraction below one with a review manifest')
    if args.algorithm != 'bc' and (initialize_from or correction_spec or fraction):
        raise ValueError('Reviewed correction fine-tuning currently supports BC only')
    args._training_ranges = load_ranges(args.buffers,
        restored_meta.get('training_data', {}).get('training_ranges', {}) if args.resume else None)
    manifests,data,commit_hashes=load_dataset(args, split_spec, correction_spec)
    if any(m['schema']!=SCHEMA for m in manifests):
        raise ValueError('Use the common session dataset, not a historical diagnostic contract')
    first=manifests[0]
    task=json.loads((Path(first['episode_path'])/'session.json').read_text())['contract']
    if any(m['contract_sha256']!=digest(task) for m in manifests):
        raise ValueError('Mixed training contracts')
    if restored_meta and split_spec != restored_meta.get('training_data',{}).get('frozen_split'):
        raise ValueError('Frozen learning split cannot change while resuming')
    if restored_meta and (restored_meta['contract_sha256']!=digest(task) or restored_meta['model']['kind']!=args.algorithm):
        raise ValueError('Resume contract/algorithm differs')
    if restored_meta and args.encoder and args.encoder!=restored_meta['model']['encoder']:
        raise ValueError('Cannot change encoder during optimizer resume')
    model=restored_meta['model'] if restored_meta else dict(kind=args.algorithm,encoder=args.encoder or 'resnet-pretrained',seed=args.seed,architecture='pixel-v1')
    if not restored_meta and args.algorithm == 'bc':
        from .training_defaults import configure_new_bc
        model = configure_new_bc(model)
    from .model_cameras import select_image_keys, require_same_cameras
    requested = getattr(args, 'image_keys', None)
    if restored_meta:
        keys = require_same_cameras(task, model, requested)
    else:
        keys = select_image_keys(task, requested)
        if requested is not None:
            model['image_keys'] = list(keys)
    rng=np.random.default_rng(args.seed)
    valid_ids=set(args.validation_episode or [])
    if split_spec:
        if valid_ids and valid_ids != set(split_spec['validation_episode_ids']):
            raise ValueError('Validation override differs from frozen split')
        valid_ids = set(split_spec['validation_episode_ids'])
    all_ids={m['episode_id'] for m in manifests}
    successful_demo_ids=sorted({r['infos']['episode_id'] for r in data['demo_buffer']})
    if restored_meta:
        if valid_ids and valid_ids!=set(restored_meta['validation_episode_ids']):
            raise ValueError('Validation split cannot change while resuming')
        valid_ids=set(restored_meta['validation_episode_ids'])
        if args.resume:
            rng.bit_generator.state=restored_meta['data_rng']
    elif not valid_ids:
        if len(successful_demo_ids)<2:
            raise ValueError('Collect at least two successful demo episodes for a disjoint validation split')
        rng.shuffle(successful_demo_ids)
        valid_ids=set(successful_demo_ids[:max(1,round(.2*len(successful_demo_ids)))])
    if not valid_ids<=all_ids:
        raise ValueError('Validation episode is absent')
    valid=[r for r in data['demo_buffer'] if r['infos']['episode_id'] in valid_ids]
    completed_ids={m['episode_id'] for m in manifests if m['final']['outcome'] in ('success','failure')}
    def training_rows(rows):
        return [r for r in rows if r['infos']['episode_id'] not in valid_ids and r['infos']['episode_id'] in completed_ids
                and (not split_spec or r['infos']['episode_id'] in split_spec['training_episode_ids'])]
    demos=training_rows(data['demo_buffer'])
    corrections=training_rows(data['intervention_buffer'])
    online=training_rows(data['buffer'])
    if not demos or not valid or not online:
        raise ValueError('Need nonempty train demos, validation demos and complete replay')
    state_input, vision = getattr(args,'state_input',None), getattr(args,'vision',None)
    learning_rate = getattr(args,'learning_rate',None)
    visual_history = getattr(args,'visual_history',None)
    if visual_history is not None and not 1 <= visual_history <= 32:
        raise ValueError('Visual history must be in 1..32')
    if learning_rate is not None and (not np.isfinite(learning_rate) or learning_rate <= 0):
        raise ValueError('Learning rate must be finite and positive')
    if args.algorithm != 'bc' and any(v is not None for v in (state_input,vision,learning_rate,visual_history)):
        raise ValueError('Input selection and learning-rate override currently apply to BC only')
    if restored_meta:
        inputs = model.get('inputs',{})
        for given, actual in ((state_input, inputs.get('state_mode')),(vision,inputs.get('vision')),
                              (visual_history,inputs.get('visual_history',1))):
            if given is not None and given != actual:
                raise ValueError('Cannot change BC model inputs/optimizer during resume')
        if args.resume and learning_rate is not None and learning_rate != model.get('learning_rate',3e-4):
            raise ValueError('Cannot change learning rate during optimizer resume')
        if initialize_from:
            model = dict(model, seed=args.seed)
            if learning_rate is not None:
                model['learning_rate'] = learning_rate
    else:
        if state_input is not None or vision is not None or visual_history is not None:
            from .model_inputs import fit_inputs
            model['inputs'] = fit_inputs(demos, state_input or 'full', vision or 'both',visual_history or 1)
            model['architecture'] = 'pixel-input-v2'
            if (visual_history or 1)>1:
                model['augmentation'] = 'temporal-consistent-crop-v1'
        if learning_rate is not None:
            model['learning_rate'] = learning_rate
    history_length=model.get('inputs',{}).get('visual_history',1)
    if args.algorithm == 'bc':
        corrections = correction_rows(data['buffer'], manifests, correction_spec,
                                      history_length, keys)
        # Check the quota without advancing the training RNG.
        sample_bc(demos, corrections, args.batch_size, fraction, np.random.default_rng(0))
    args.output.mkdir(parents=True,exist_ok=False)
    split=dict(contract_sha256=digest(task),validation_episode_ids=sorted(valid_ids),
        training_episode_ids=sorted({r['infos']['episode_id'] for r in online}),
        commits=commit_hashes,frozen_split=split_spec,training_ranges=args._training_ranges,
        test_episode_ids=[] if not split_spec else split_spec['test_episode_ids'],
        counts=dict(demo=len(demos),intervention=len(corrections),buffer=len(online),validation=len(valid)))
    if correction_spec:
        split.update(correction_review=correction_spec, correction_fraction=fraction,
            correction_episode_ids=sorted({r['infos']['episode_id'] for r in corrections}))
    initialization = None if not initialize_from else dict(path=str(initialize_from.resolve()),
        state_sha256=restored_meta['state_sha256'],parent_step=restored_meta['step'],
        optimizer_reset=True,input_normalization_preserved=True)
    atomic_json(args.output/'data-split.json',split)
    atomic_json(args.output/'training-config.json',dict(model=model,updates=args.updates,
        batch_size=args.batch_size,checkpoint_period=args.checkpoint_period,seed=args.seed,
        split=split,initialization=initialization,source_sha256={p.name:file_hash(p) for p in Path(__file__).parent.glob('*.py')}))
    if history_length>1:
        from .model_inputs import history_records
        demos=history_records(demos,history_length,keys)
        valid=history_records(valid,history_length,keys)
    from .model_inputs import actionable_records
    demos, valid, online, corrections = map(actionable_records, (demos, valid, online, corrections))
    if not demos or not valid or not online:
        raise ValueError('No actionable train/validation transitions after input recovery filtering')
    agent=create_agent(task,model)
    from serl_launcher.utils.offline_training import restore_snapshot,save_snapshot,parameter_delta,bc_validation,json_value
    if args.resume:
        state,_=restore_snapshot(args.resume,agent.state)
        agent=agent.replace(state=state)
    elif initialize_from:
        from serl_launcher.utils.offline_training import initialize_parameters
        state,_=initialize_parameters(initialize_from,agent.state)
        agent=agent.replace(state=state)
    initial=agent.state.params
    first_step=int(agent.state.step)
    best=float('inf');best_checkpoint=None;last_checkpoint=None
    from .bc_evaluation import evaluate
    monitor_indices = np.linspace(0,len(demos)-1,min(1024,len(demos)),dtype=int)
    monitor = [demos[i] for i in monitor_indices]
    began=time.monotonic()
    sample_counts = dict(demo=0, correction=0)
    with (args.output/'metrics.jsonl').open('x') as log:
        initial_metrics=evaluate(agent,valid,args.batch_size)
        if args.resume:
            best=initial_metrics['normalized_action_mse'];best_checkpoint=args.resume
        initial_correction = evaluate(agent,corrections,args.batch_size) if corrections else None
        log.write(json.dumps(dict(step=first_step,validation=initial_metrics,
                                 correction_training_evaluation=initial_correction))+'\n');log.flush()
        for update in range(1,args.updates+1):
            def draw(pool,count):
                return [pool[i] for i in rng.integers(len(pool),size=count)]
            if args.algorithm=='bc':
                chosen, counts=sample_bc(demos,corrections,args.batch_size,fraction,rng)
                for key, value in counts.items():
                    sample_counts[key] += value
            else:
                count=args.batch_size//2
                chosen=draw(online,args.batch_size-count)+draw(demos+corrections,count)
            agent,metrics=agent.update(batch(chosen))
            import jax
            simple=json_value(jax.device_get(dict(metrics)))
            if not all(np.isfinite(np.asarray(v)).all() for v in jax.tree_util.tree_leaves(simple)):
                raise FloatingPointError('Nonfinite training metric')
            if update%args.checkpoint_period==0 or update==args.updates:
                validation=evaluate(agent,valid,args.batch_size)
                train_evaluation=evaluate(agent,monitor,args.batch_size)
                meta=dict(model=model,contract=task,contract_sha256=digest(task),
                    data_rng=rng.bit_generator.state,validation_episode_ids=sorted(valid_ids),
                    training_data=split,validation=validation,parent=None if parent is None else str(parent.resolve()),
                    initialization=initialization)
                last_checkpoint=save_snapshot(args.output/'checkpoints',agent.state,meta)
                from .framewise_evaluation import record_checkpoint_metrics
                record_checkpoint_metrics(agent,valid,last_checkpoint,args.output/'framewise'/last_checkpoint.name)
                if validation['normalized_action_mse']<best:
                    best=validation['normalized_action_mse'];best_checkpoint=last_checkpoint
                log.write(json.dumps(dict(step=int(agent.state.step),training=simple,training_evaluation=train_evaluation,
                    correction_training_evaluation=evaluate(agent,corrections,args.batch_size) if corrections else None,
                    sampled_transitions=sample_counts,
                    validation=validation,seconds=time.monotonic()-began))+'\n');log.flush()
                print(f'{args.algorithm} update={int(agent.state.step)} checkpoint={last_checkpoint}',flush=True)
    delta=parameter_delta(initial,agent.state.params)
    if delta==0:
        raise RuntimeError('Training produced no parameter changes')
    restored,_=restore_snapshot(last_checkpoint,agent.state)
    from serl_launcher.utils.offline_training import tree_equal
    if not tree_equal(restored,agent.state):
        raise RuntimeError('Checkpoint restore did not reproduce training state')
    report=dict(status='passed',algorithm=args.algorithm,backend=task['backend'],first_step=first_step,
        final_step=int(agent.state.step),parameter_max_abs_change=delta,restore_verified=True,
        latest_checkpoint=str(last_checkpoint.resolve()),best_validation_checkpoint=str(best_checkpoint.resolve()),
        validation_metric='action MSE, not insertion success rate',task_rollout_evaluated=False)
    report.update(sampled_transitions=sample_counts,initialization=initialization)
    atomic_json(args.output/'report.json',report)
    print(report,flush=True)
    return 0
