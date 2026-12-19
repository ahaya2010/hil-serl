#!/usr/bin/env python3
"""BC-initialized SAC Learner, optionally concurrent with Agentlace Actors."""
import argparse
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
for package in ('serl_robot_infra','serl_launcher'):
    sys.path.insert(0,str(ROOT/package))
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image-keys', nargs='+', help='Optional assertion of BC model cameras; inherited from BC checkpoint by default')
    parser.add_argument('--bc-checkpoint',type=Path,required=True)
    parser.add_argument('--audit',type=Path,required=True)
    parser.add_argument('--buffers',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--insertion-manifest',type=Path,required=True,
                        help='Derived insertion prefixes pinned to a passed visual reward acceptance')
    parser.add_argument('--experimental-offline',action='store_true',help='Offline diagnostic only: unvalidated visual or explicitly reviewed human rewards')
    parser.add_argument('--reward-source',choices=('visual','human-annotations'),default='visual')
    parser.add_argument('--critic-checkpoint',type=Path,help='Warm start shared encoder/Q/target from critic-only pretraining; fresh optimizers')
    parser.add_argument('--train-resnet', action=argparse.BooleanOptionalAction, default=None,
                        help='Unfreeze ResNet backbone through critic gradients; default frozen, resume inherits')
    parser.add_argument('--target-entropy',type=float,default=None,help='Default minus action dimension / 2')
    parser.add_argument('--temperature-init',type=float,default=.01,help='Initial alpha; automatic temperature updates remain enabled')
    parser.add_argument('--fixed-temperature', type=float, help='Constant alpha; disables temperature optimizer')
    parser.add_argument('--resume',type=Path,help='Continue a previous insertion SAC state/optimizer; no repeated critic warmup')
    parser.add_argument('--warmup',type=int,default=0,help='Optional critic-only optimizer steps before joint learner steps')
    parser.add_argument('--updates',type=int,default=1500)
    parser.add_argument('--batch-size',type=int,default=256)
    parser.add_argument('--cta-ratio',type=int,default=2,help='Critic updates per Actor/Temperature update; fresh batch each time')
    parser.add_argument('--terminal-fraction',type=float,default=0.,help='Reserved terminal fraction within each 50%% pool; 0 keeps uniform sampling')
    parser.add_argument('--data-snapshot',type=Path,help='Frozen SAC metadata partitions only; still initialize fresh from BC')
    parser.add_argument('--checkpoint-period',type=int,default=250)
    parser.add_argument('--actor-lr',type=float,default=3e-4)
    parser.add_argument('--critic-lr',type=float,default=3e-4)
    parser.add_argument('--temperature-lr',type=float,default=3e-4)
    parser.add_argument('--discount',type=float,default=.98)
    parser.add_argument('--bc-actor-weight', type=float, default=0.,
                        help='Soft BC weight on deterministic actor output; 0 disables; SAC sampling/entropy retained')
    parser.add_argument('--bc-source', choices=('demo', 'success-human', 'human-legacy'),
                        help='BC labels: default demo for SAC, human-legacy for old deterministic diagnostics')
    parser.add_argument('--deterministic-ablation', action='store_true',
                        help='Offline zero action-sampling noise, no entropy or temperature updates; variance head unused')
    parser.add_argument('--initial-std',type=float,default=None,
                        help='Optional reset; default preserves variance learned by the new NLL BC model')
    parser.add_argument('--std-max',type=float,default=None,
                        help='Pre-tanh Gaussian std cap; fresh run default 5, resume inherits checkpoint')
    parser.add_argument('--fixed-std', type=float, default=None,
                        help='Constant pre-tanh Gaussian std; preserves BC parameter shape; fresh run only or same value on resume')
    parser.add_argument('--seed',type=int,default=43)
    parser.add_argument('--validate-only',action='store_true',help='Load data/models, evaluate and save initial checkpoint; no updates or service')
    parser.add_argument('--serve',action='store_true',help='Serve concurrent Actors during the update budget; Ctrl-C checkpoints and exits')
    parser.add_argument('--watch-replay', action='store_true', help='In serve mode, classify new committed demo/online episodes on the Learner')
    parser.add_argument('--trainer-port',type=int,default=5598)
    parser.add_argument('--broadcast-port',type=int,default=5599)
    parser.add_argument('--publish-period',type=int,default=50)
    parser.add_argument('--online-utd',type=float,default=0.,help='Legacy extra learner-step budget per imported transition; 0 disables and stops at --updates')
    parser.add_argument('--online-block-steps',type=int,default=50,help='Serve: updates before waiting for new episodes')
    parser.add_argument('--online-block-episodes',type=int,default=10,help='Serve: newly admitted complete episodes required per next block')
    parser.add_argument('--online-capacity',type=int,default=100000,help='Maximum online transitions retained in the in-memory sampling pool')
    args=parser.parse_args()
    if args.fixed_temperature is not None and (not math.isfinite(args.fixed_temperature) or args.fixed_temperature < 0 or args.deterministic_ablation):
        parser.error('fixed-temperature must be nonnegative and separate from deterministic-ablation')
    if args.fixed_std is not None:
        if not math.isfinite(args.fixed_std) or not 1e-5 <= args.fixed_std <= (args.std_max if args.std_max is not None else 5.):
            parser.error('--fixed-std must be finite and between 1e-5 and --std-max')
        if args.deterministic_ablation or args.initial_std is not None:
            parser.error('--fixed-std is separate from initial-std and zero-noise ablation')
    if not math.isfinite(args.bc_actor_weight) or args.bc_actor_weight < 0:
        parser.error('--bc-actor-weight must be finite and nonnegative')
    if args.deterministic_ablation and args.serve:
        parser.error('Deterministic ablation is offline diagnostic only')
    if args.std_max is not None and (not math.isfinite(args.std_max) or args.std_max < 1e-5):
        parser.error('--std-max must be finite and >= 1e-5')
    if not args.resume and args.initial_std is not None and (not math.isfinite(args.initial_std) or not 1e-5 <= args.initial_std <= (args.std_max if args.std_max is not None else 5.0)):
        parser.error('--initial-std must be between 1e-5 and --std-max')
    if args.watch_replay and (not args.serve or args.reward_source != 'visual'):
        parser.error('--watch-replay requires visual-reward --serve')
    if args.data_snapshot and args.resume:
        parser.error('Data snapshot cannot be combined with resume')
    if args.experimental_offline and args.serve:
        parser.error('Experimental unvalidated reward cannot run an Actor-Learner service')
    if args.reward_source == 'human-annotations' and not args.experimental_offline:
        parser.error('Human annotation rewards require --experimental-offline')
    if args.warmup<0 or args.updates<1 or args.checkpoint_period<1 or args.batch_size<2 or args.batch_size%2 or args.cta_ratio<1:
        parser.error('Nonnegative warmup, positive updates/period/cta-ratio and even batch size >=2 required')
    quota=args.batch_size//2*args.terminal_fraction
    if not 0<=args.terminal_fraction<=1 or abs(quota-round(quota))>1e-8:
        parser.error('Terminal fraction must give an integer quota per half-batch')
    if not 0<args.discount<1 or not 0<args.actor_lr<1 or not 0<args.critic_lr<1 or not 0<args.temperature_lr<1:
        parser.error('Invalid learning rate/discount')
    if args.publish_period<1 or not 0<=args.online_utd<100 or args.online_capacity<1:
        parser.error('Invalid publication period, online UTD or capacity')
    if args.online_block_steps < 1 or args.online_block_episodes < 1:
        parser.error('Online block steps and episodes must be positive')
    if args.serve and args.online_utd != 0:
        parser.error('Episode-paced serving requires --online-utd 0')
    if (not math.isfinite(args.temperature_init) or args.temperature_init <= 0
            or (args.target_entropy is not None and not math.isfinite(args.target_entropy))):
        parser.error('Finite target entropy and positive initial alpha required')
    if args.critic_checkpoint and (args.resume or args.initial_std is not None):
        parser.error('Critic warm start cannot combine with resume or initial-std override')
    import numpy as np
    import jax
    from luoshi_env.episodes import digest,file_hash
    from luoshi_env.policies import create_agent
    from luoshi_env.sac_agent import initialize_from_bc
    from luoshi_env.model_inputs import transform_observation
    from luoshi_env.sac_data import make_split,load_pools,BalancedReplaySampler,load_split_snapshot
    from luoshi_env.insertion_task import load_manifest,filter_split,extend_split
    from luoshi_env.learning import batch
    from luoshi_env.bc_evaluation import evaluate
    from serl_launcher.utils.offline_training import restore_snapshot,save_snapshot,parameter_delta,json_value,tree_equal
    from usb_insertion.recording import atomic_json
    meta=json.loads((args.bc_checkpoint/'metadata.json').read_text())
    if meta['model']['kind']!='bc' or meta['model']['encoder']!='resnet-pretrained':
        raise ValueError('Require compatible pretrained ResNet BC')
    from luoshi_env.model_cameras import require_same_cameras
    selected_keys = require_same_cameras(meta['contract'], meta['model'], args.image_keys)
    audit=json.loads(args.audit.read_text())
    split=(load_split_snapshot(args.data_snapshot,meta,args.buffers) if args.data_snapshot
           else make_split(audit,meta,args.buffers,args.seed))
    resume_meta = json.loads((args.resume/'metadata.json').read_text()) if args.resume else None
    if not resume_meta and (meta['model'].get('loss') != 'nll'
            or meta['model'].get('hidden_dims') != [512,512,512]
            or not meta['model'].get('tanh_squash_distribution')):
        parser.error('Fresh shared SAC requires a new 512x512x512 bounded NLL BC checkpoint; old BC5500 is preserved for legacy inference/resume')
    prior_bc_source = (resume_meta['model']['sac'].get('bc_source', 'human-legacy')
                       if resume_meta else None)
    args.bc_source = args.bc_source or prior_bc_source or (
        'human-legacy' if args.deterministic_ablation else 'demo')
    if resume_meta:
        if args.train_resnet is not None and args.train_resnet != resume_meta['model']['sac'].get('train_resnet', False):
            raise ValueError('Resume must retain checkpoint train_resnet setting')
        if args.fixed_temperature is not None and args.fixed_temperature != resume_meta['model']['sac'].get('fixed_temperature'):
            raise ValueError('Resume cannot change fixed_temperature')
        if args.cta_ratio != resume_meta.get('update_schedule', {}).get('cta_ratio', 1):
            raise ValueError('Resume must retain --cta-ratio; legacy checkpoints require --cta-ratio 1')
        if args.bc_actor_weight != resume_meta['model']['sac'].get('bc_actor_weight', 0.):
            raise ValueError('Resume must retain BC actor weight')
        if args.bc_actor_weight > 0 and args.bc_source != prior_bc_source:
            raise ValueError('Resume must retain BC source')
        if args.deterministic_ablation != bool(resume_meta['model']['sac'].get('deterministic_ablation', False)):
            raise ValueError('Resume must retain deterministic-ablation mode')
        if args.std_max is not None and args.std_max != resume_meta['model']['sac'].get('std_max', 5.0):
            raise ValueError('Resume must retain checkpoint std_max; use a fresh run for a different cap')
        if args.fixed_std is not None and args.fixed_std != resume_meta['model']['sac'].get('fixed_std'):
            raise ValueError('Resume must retain checkpoint fixed_std; start a fresh experiment to change it')
        if resume_meta.get('sampling',{}).get('terminal_fraction',0.) != args.terminal_fraction:
            raise ValueError('Resume must explicitly retain the checkpoint terminal-fraction')
        require_same_cameras(meta['contract'], resume_meta['model'], selected_keys)
        if bool(resume_meta.get('experimental_offline')) != args.experimental_offline:
            raise ValueError('Cannot change experimental reward status when resuming')
        if (resume_meta.get('task_objective') != 'insertion_only'
                or resume_meta['model']['kind'] != 'sac' or resume_meta['contract'] != meta['contract']
                or resume_meta['initialization']['parent_sha256'] != meta['state_sha256']):
            raise ValueError('Resume requires compatible insertion SAC from this BC checkpoint')
        split=extend_split(resume_meta.get('partition_split', resume_meta['training_data']),split)
    if args.reward_source == 'human-annotations':
        from luoshi_env.human_insertion_reward import load_human_manifest
        prefixes=load_human_manifest(args.insertion_manifest,args.buffers)
        reward_name='human_annotated_insertion_terminal_0_1'
    else:
        prefixes=load_manifest(args.insertion_manifest,args.buffers,allow_unvalidated=args.experimental_offline)
        reward_name=('experimental_visual_insertion_terminal_0_1' if args.experimental_offline
                     else ('operator_accepted_visual_insertion_terminal_0_1' if prefixes.get('reward_validation_status') == 'operator_accepted' else 'validated_visual_insertion_terminal_0_1'))
    if resume_meta and resume_meta.get('reward_source') != reward_name:
        raise ValueError('Cannot change reward source when resuming')
    if prefixes['contract_sha256'] != digest(meta['contract']):
        raise ValueError('Insertion manifest differs from BC input contract')
    partition_split=split
    split=filter_split(split,prefixes)
    args.output.mkdir(parents=True,exist_ok=False)
    model=dict(meta['model'],kind='sac',architecture='shared-sac-v2',seed=args.seed,
        sac=dict(actor_lr=args.actor_lr,critic_lr=args.critic_lr,temperature_lr=args.temperature_lr,
                 temperature_init=args.temperature_init,initial_std=args.initial_std,std_max=args.std_max if args.std_max is not None else 5.0,
                 actor_hidden_dims=[512,512,512],bc_actor_weight=args.bc_actor_weight,
                 discount=args.discount,tau=.005,target_entropy=args.target_entropy if args.target_entropy is not None else -meta['contract']['action_shape'][0]/2))
    if args.bc_actor_weight > 0:
        model['sac']['bc_actor_weight'] = args.bc_actor_weight
        model['sac']['bc_source'] = args.bc_source
    if args.fixed_std is not None:
        model['sac']['fixed_std'] = args.fixed_std
    if args.train_resnet is not None:
        model['sac']['train_resnet'] = args.train_resnet
    if args.fixed_temperature is not None:
        model['sac']['fixed_temperature'] = args.fixed_temperature
    if args.deterministic_ablation:
        model['sac']['deterministic_ablation'] = True
        model['sac']['effective_action_std'] = 0.0
        model['sac']['effective_alpha'] = 0.0
    if resume_meta:
        model=resume_meta['model']
        args.warmup=0
    config=dict(model=model,bc_checkpoint=str(args.bc_checkpoint.resolve()),bc_sha256=meta['state_sha256'],
        audit_sha256=file_hash(args.audit),split=split,warmup=args.warmup,updates=args.updates,
        batch_size=args.batch_size,reward=reward_name,cta_ratio=args.cta_ratio,
        update_units='updates/checkpoint-period are learner steps; checkpoint step is total optimizer updates',
        terminal_fraction=args.terminal_fraction,
        data_snapshot=str(args.data_snapshot.resolve()) if args.data_snapshot else None,
        data_snapshot_sha256=file_hash(args.data_snapshot) if args.data_snapshot else None,
        experimental_offline=args.experimental_offline,reward_validation_status=prefixes.get('reward_validation_status','passed'),
        insertion_manifest=str(args.insertion_manifest.resolve()),
        insertion_manifest_sha256=file_hash(args.insertion_manifest),task_objective='insertion_only',
        resume=str(args.resume.resolve()) if args.resume else None,
        actor_learner=args.serve,watch_replay=args.watch_replay,online_utd=args.online_utd,online_capacity=args.online_capacity,
        online_pacing=dict(block_steps=args.online_block_steps,episodes_per_block=args.online_block_episodes) if args.serve else None,
        sampling='50% demo+intervention, 50% online full replay; replacement within pools',
        source_sha256={p.name:file_hash(p) for p in (ROOT/'serl_robot_infra/luoshi_env').glob('*.py')},
        hardware_connected=False,visual_reward_active=args.reward_source=='visual')
    atomic_json(args.output/'training-config.json',config)
    atomic_json(args.output/'progress.json',dict(status='loading',step=0,total=args.warmup+args.updates))
    task=meta['contract'];pools,counts=load_pools(args.buffers,split,dict(task,contract_sha256=digest(task)),model['inputs']['visual_history'],prefixes,image_keys=selected_keys)
    from luoshi_env.sac_data import pool_summary
    atomic_json(args.output/'pool-summary.json',pool_summary(pools))
    sampler=BalancedReplaySampler(pools,args.batch_size,args.terminal_fraction)
    from luoshi_env.actor_regularization import eligible_bc_keys
    human_keys = eligible_bc_keys(pools['human'], split, args.bc_source)
    def training_batch(rows):
        result = batch(rows)
        if args.bc_actor_weight > 0:
            from luoshi_env.actor_regularization import human_action_mask
            mask = np.asarray(human_action_mask(rows, human_keys), dtype=np.float32)
            result = result.copy(add_or_replace={'bc_mask': mask})
        return result
    config['sampling_detail']=sampler.description()
    atomic_json(args.output/'training-config.json',config)
    from luoshi_env.sac_evaluation import make_terminal_evaluator
    terminal_evaluate=make_terminal_evaluator(pools,args.batch_size)
    bc=create_agent(task,meta['model']);state,_=restore_snapshot(args.bc_checkpoint,bc.state);bc=bc.replace(state=state)
    agent=initialize_from_bc(create_agent(task,model),bc,
        initial_std=(args.initial_std if model.get('architecture') == 'shared-sac-v2'
                     else model['sac'].get('initial_std',.05)))
    initial=agent.state.params
    check=batch(pools['validation'][:args.batch_size])['observations']
    parity=float(np.max(np.abs(np.asarray(bc.sample_actions(check,argmax=True))-np.asarray(agent.sample_actions(check,argmax=True)))))
    if parity>1e-6:
        raise AssertionError('BC to SAC action mismatch: '+str(parity))
    critic_initialization = None
    if args.critic_checkpoint:
        from luoshi_env.sac_warmstart import initialize_from_critic
        agent,critic_initialization = initialize_from_critic(agent,bc,args.critic_checkpoint,
            args.bc_checkpoint,model,task)
        initial=agent.state.params
        config['critic_initialization']=critic_initialization
        atomic_json(args.output/'training-config.json',config)
    rng=np.random.default_rng(args.seed)
    if args.resume:
        state,_=restore_snapshot(args.resume,agent.state)
        agent=agent.replace(state=state)
        rng.bit_generator.state=resume_meta['data_rng']
        initial=agent.state.params
    start_step=int(agent.state.step)
    start_learner_step = resume_meta.get('learner_steps', start_step) if resume_meta else 0
    step = 0
    from luoshi_env.learner_pacing import EpisodeUpdateGate
    gate = EpisodeUpdateGate(args.online_block_steps,args.online_block_episodes,
                            resume_meta.get('online_pacing') if resume_meta else None) if args.serve else None
    began=time.monotonic()
    def metadata(validation):
        if args.deterministic_ablation:
            assert tree_equal(initial['modules_temperature'], agent.state.params['modules_temperature'])
            assert tree_equal(initial['modules_actor']['Dense_1'], agent.state.params['modules_actor']['Dense_1'])
        return dict(model=model,contract=task,contract_sha256=digest(task),parent=str(args.bc_checkpoint.resolve()),
            initialization=dict(parent_step=meta['step'],parent_sha256=meta['state_sha256'],action_max_abs_error=parity),
            critic_initialization=critic_initialization,
            training_data=split,partition_split=partition_split,data_rng=rng.bit_generator.state,validation=validation,
            sampling=sampler.description(),online_pacing=gate.snapshot() if gate else None,
            learner_steps=start_learner_step+step,
            update_schedule=dict(cta_ratio=args.cta_ratio, batch_size=args.batch_size,
                                 online_utd=args.online_utd, optimizer_steps=int(agent.state.step)),
            validation_episode_ids=split['demo_validation'],reward_source=config['reward'],
            task_objective='insertion_only',insertion_manifest_sha256=config['insertion_manifest_sha256'],
            experimental_offline=args.experimental_offline,diagnostic_only=args.deterministic_ablation or args.experimental_offline,deployable=not (args.experimental_offline or args.deterministic_ablation),
            reward_validation_status=config['reward_validation_status'])
    def online_td_metrics():
        from flax.core import freeze
        # Spread the fixed diagnostic batch over all held-out episodes.
        selected=[pools['online_validation'][i] for i in
                  np.linspace(0,len(pools['online_validation'])-1,args.batch_size,dtype=int)]
        data=dict(batch(selected))
        for key in ('observations','next_observations'):
            data[key]=transform_observation(data[key],model['inputs'],selected_keys)
        loss,details=agent.agent.critic_loss_fn(freeze(data),agent.state.params,jax.random.PRNGKey(123))
        return json_value(jax.device_get(details))
    baseline=evaluate(agent,pools['validation'],args.batch_size)
    baseline['online_td_diagnostic']=online_td_metrics()
    baseline['terminal_diagnostic']=terminal_evaluate(agent)
    saved=save_snapshot(args.output/'checkpoints',agent.state,metadata(baseline))
    validation=baseline
    atomic_json(args.output/'latest.json',dict(checkpoint=str(saved.resolve()),step=start_step,validation=validation))
    if args.validate_only:
        atomic_json(args.output/'report.json',dict(status='validated',optimizer_updates=0,
            checkpoint=str(saved.resolve()),critic_initialization=critic_initialization,
            hardware_connected=False,service_started=False))
        return
    step=0;new_online_steps=0;interrupted=False;failed=False
    sampling_counts=dict(transitions=0,positive_reward_transitions=0,zero_reward_terminal_transitions=0)
    base_human_count=len(pools['human'])
    with ExitStack() as stack:
        log=stack.enter_context((args.output/'metrics.jsonl').open('x'))
        service=None
        if args.serve:
            from luoshi_env.actor_learner import LearnerService,protocol,load_live_episode
            # Compile both optimizer paths before an Actor can arm hardware.
            probe_batch=training_batch(sampler.sample(np.random.default_rng(args.seed)))
            probe=agent
            for networks in (frozenset(['critic']),frozenset(['actor','critic','temperature'])):
                probe,probe_metrics=probe.update(probe_batch,networks_to_update=networks)
                jax.block_until_ready(probe_metrics)
            del probe,probe_batch
            identity=protocol(model,task,prefixes['classifier_sha256'])
            loader=lambda entry:load_live_episode(args.buffers,entry,task,prefixes['classifier_sha256'],model['inputs']['visual_history'],image_keys=selected_keys)
            if args.watch_replay:
                from luoshi_env.live_replay import VisualReplayLoader, CommitWatcher
                from luoshi_env.reward_inference import VisualInsertionModel, load_acceptance
                acceptance = load_acceptance(prefixes['reward_acceptance']['path'],task)
                visual_model = VisualInsertionModel(acceptance['checkpoint'],task)
                loader = VisualReplayLoader(args.buffers,args.output/'visual-relabels',visual_model,
                                            acceptance,model['inputs']['visual_history'],selected_keys)
            service=stack.enter_context(LearnerService(args.output,identity,loader,args.trainer_port,
                args.broadcast_port,seen=partition_split['commit_sha256']))
            if args.watch_replay:
                stack.enter_context(CommitWatcher(args.buffers,service,seen=partition_split['commit_sha256']))
            service.publish(agent.state.params['modules_actor'],agent.state.step,
                            learner_step=start_learner_step)
            atomic_json(args.output/'ready.json',dict(identity=identity,checkpoint=str(saved.resolve()),
                reward_acceptance=prefixes['reward_acceptance']['path'],
                buffers=str(args.buffers.resolve()),trainer_port=args.trainer_port,broadcast_port=args.broadcast_port,
                watch_replay=args.watch_replay,publish_period=args.publish_period,
                publication_unit='learner_step',online_pacing=config['online_pacing']))
            print('Actor–Learner ready; Actor may collect while this Learner updates.',flush=True)
        try:
            while True:
                if service:
                    arrived=service.drain()
                    for entry,rows in arrived:
                        eid=entry['episode_id']
                        is_demo = rows[0]['infos'].get('collection_mode') == 'demo'
                        if is_demo:
                            pools['human'].extend(rows)
                        else:
                            pools['online'].extend(rows)
                            pools['human'].extend(r for r in rows if r['infos']['action_source']=='human' and r['infos']['takeover_id']>0)
                        if len(pools['online'])>args.online_capacity:
                            del pools['online'][:-args.online_capacity]
                        excess=len(pools['human'])-base_human_count-args.online_capacity
                        if excess>0:del pools['human'][base_human_count:base_human_count+excess]
                        for frozen in (split,partition_split):
                            frozen['demo_train' if is_demo else 'online_train'].append(eid)
                            frozen['commit_sha256'][eid]=entry['commit_sha256']
                            if not is_demo:
                                frozen['online_outcomes'][eid]=rows[-1]['infos']['outcome']
                        new_online_steps+=len(rows)
                        if gate:
                            gate.admit(eid,rows[-1]['infos']['outcome'])
                        counts['async_online_train']=new_online_steps
                        atomic_json(args.output/'incoming'/(eid+'-result.json'),dict(status='loaded',steps=len(rows),**entry))
                    if arrived:
                        sampler.refresh(pools)
                        human_keys = eligible_bc_keys(pools['human'], split, args.bc_source)
                        atomic_json(args.output/'async-data.json',dict(new_online_steps=new_online_steps,
                            online_pool=len(pools['online']),human_pool=len(pools['human'])))
                budget=args.warmup+args.updates+int(new_online_steps*args.online_utd)
                if step>=budget:
                    if not service or args.online_utd == 0:break
                    atomic_json(args.output/'progress.json',dict(status='waiting_for_online',step=int(agent.state.step),learner_step=start_learner_step+step,
                        online_steps_received=new_online_steps,total_allowed_updates=budget))
                    time.sleep(.5)
                    continue
                if gate and gate.waiting:
                    log.flush()
                    atomic_json(args.output/'progress.json',dict(status='waiting_for_episodes',
                        step=int(agent.state.step),learner_step=start_learner_step+step,
                        total_allowed_updates=budget,online_steps_received=new_online_steps,
                        online_pacing=gate.progress()))
                    time.sleep(.5)
                    continue
                step+=1
                from luoshi_env.training_defaults import learner_update
                def next_training_batch():
                    sampled=sampler.sample(rng)
                    sampling_counts['transitions']+=len(sampled)
                    sampling_counts['positive_reward_transitions']+=sum(float(r['rewards'])>0 for r in sampled)
                    sampling_counts['zero_reward_terminal_transitions']+=sum(bool(r['dones']) and float(r['rewards'])==0 for r in sampled)
                    return training_batch(sampled)
                agent,metrics=learner_update(agent,next_training_batch,
                    cta_ratio=args.cta_ratio,critic_only=step<=args.warmup)
                values=json_value(jax.device_get(metrics))
                if not all(np.isfinite(np.asarray(x)).all() for x in jax.tree_util.tree_leaves(values)):
                    raise FloatingPointError('Nonfinite SAC metrics')
                if gate:
                    gate.updated()
                log.write(json.dumps(dict(step=int(agent.state.step),learner_step=start_learner_step+step,round_step=step,phase='critic_warmup' if step<=args.warmup else 'sac',
                    seconds=time.monotonic()-began,metrics=values))+'\n')
                if step%25==0:
                    log.flush();atomic_json(args.output/'progress.json',dict(status='training',step=int(agent.state.step),learner_step=start_learner_step+step,
                        total_allowed_updates=budget,online_steps_received=new_online_steps,online_pacing=gate.progress() if gate else None,seconds=time.monotonic()-began,metrics=values))
                    print('SAC',step,'/',budget,values,flush=True)
                if service and (step%args.publish_period==0 or gate.waiting):
                    service.publish(agent.state.params['modules_actor'],agent.state.step,
                                    learner_step=start_learner_step+step)
                if step==args.warmup:
                    if model.get('architecture') != 'shared-sac-v2' and parameter_delta(initial['modules_actor'],agent.state.params['modules_actor'])!=0:
                        raise AssertionError('Critic warmup changed BC actor')
                if step%args.checkpoint_period==0 or step in (args.warmup,budget):
                    atomic_json(args.output/'sampling-counts.json',sampling_counts)
                    validation=evaluate(agent,pools['validation'],args.batch_size)
                    validation['online_td_diagnostic']=online_td_metrics()
                    validation['terminal_diagnostic']=terminal_evaluate(agent)
                    saved=save_snapshot(args.output/'checkpoints',agent.state,metadata(validation))
                    from luoshi_env.framewise_evaluation import record_checkpoint_metrics
                    record_checkpoint_metrics(agent,pools['framewise_validation'],saved,args.output/'framewise'/saved.name)
                    restored,_=restore_snapshot(saved,agent.state)
                    if not tree_equal(restored,agent.state):
                        raise AssertionError('Checkpoint roundtrip mismatch')
                    atomic_json(args.output/'latest.json',dict(checkpoint=str(saved.resolve()),step=int(agent.state.step),learner_step=start_learner_step+step,validation=validation))
        except KeyboardInterrupt:
            interrupted=True
            print('Stopping Learner and saving checkpoint; Actor records remain durable.',flush=True)
        except Exception as exc:
            failed=True
            atomic_json(args.output/'report.json',dict(status='failed',error=repr(exc),step=int(agent.state.step)))
            raise
        finally:
            if not failed:
                destination=args.output/'checkpoints'/f'step_{int(agent.state.step):08d}'
                if not destination.exists():
                    saved=save_snapshot(args.output/'checkpoints',agent.state,metadata(validation))
                    from luoshi_env.framewise_evaluation import record_checkpoint_metrics
                    record_checkpoint_metrics(agent,pools['framewise_validation'],saved,args.output/'framewise'/saved.name)
                else:saved=destination
                atomic_json(args.output/'latest.json',dict(checkpoint=str(saved.resolve()),step=int(agent.state.step),learner_step=start_learner_step+step,validation=validation))
                if service:service.publish(agent.state.params['modules_actor'],agent.state.step,
                                           learner_step=start_learner_step+step)
    report=dict(status='passed',experimental_offline=args.experimental_offline,
        reward_validation_status=config['reward_validation_status'],diagnostic_only=args.deterministic_ablation or args.experimental_offline,deployable=not (args.experimental_offline or args.deterministic_ablation),steps=int(agent.state.step),counts=counts,initial_action_error=parity,
        actor_change=parameter_delta(initial['modules_actor'],agent.state.params['modules_actor']),
        critic_change=parameter_delta(initial['modules_critic'],agent.state.params['modules_critic']),
        baseline_validation=baseline,final_validation=validation,checkpoint=str(saved.resolve()),
        task_rollout_evaluated=False,visual_reward_active=args.reward_source=='visual',hardware_connected=False,
        reward_source=reward_name,
        actor_learner=args.serve,operator_stopped=interrupted,online_steps_received=new_online_steps,
        online_pacing=gate.progress() if gate else None,
        learner_steps=start_learner_step+step,cta_ratio=args.cta_ratio,
        note='Learner metrics do not establish physical task success')
    atomic_json(args.output/'report.json',report)
    atomic_json(args.output/'progress.json',dict(status='stopped' if interrupted else 'passed',step=int(agent.state.step),
        learner_step=start_learner_step+step,total_allowed_learner_steps=args.warmup+args.updates+int(new_online_steps*args.online_utd)))
    print(report,flush=True)

if __name__=='__main__':
    main()
