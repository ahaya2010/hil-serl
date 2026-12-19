#!/usr/bin/env python3
"""Offline shared-encoder critic experiment on a fixed expert/failure snapshot."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import time

os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
import jax
import numpy as np

from diagnose_luoshi_critic_pretraining import terminal_metrics
from luoshi_env.critic_failure_data import load_diagnostic_snapshot
from luoshi_env.episodes import file_hash, digest
from luoshi_env.framewise_evaluation import evaluate_frames, save_framewise
from luoshi_env.learning import batch
from luoshi_env.policies import create_agent
from luoshi_env.policy_likelihood import evaluate_likelihood
from luoshi_env.sac_agent import initialize_from_bc
from luoshi_env.sac_data import BalancedReplaySampler
from luoshi_env.training_defaults import BATCH_SIZE, LEARNING_RATE, DISCOUNT, SAC_PROFILE
from serl_launcher.utils.offline_training import restore_snapshot, save_snapshot, tree_equal, parameter_delta, json_value
from usb_insertion.recording import atomic_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--bc-checkpoint', type=Path, required=True)
    parser.add_argument('--baseline-checkpoint', type=Path, required=True)
    parser.add_argument('--buffers', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=20000)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error('Positive critic updates required')
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=False)
    meta = json.loads((args.bc_checkpoint/'metadata.json').read_text())
    if (meta['model'].get('loss') != 'nll' or meta['model'].get('hidden_dims') != [512]*3
            or meta['model']['inputs'].get('visual_history') != 1):
        raise ValueError('Require current-frame NLL BC with three 512 layers')
    split, groups, terminals, _, _, _ = load_diagnostic_snapshot(args.source, args.buffers, meta['contract'])
    protected = meta['training_data']['frozen_split']
    if set(protected['training_episode_ids']) & set(split['groups']['demo_validation'] + split['groups']['failure_validation']):
        raise ValueError('New BC has seen critic validation episodes')
    if set(split['groups']['demo_train'] + split['groups']['failure_train']) & set(protected['validation_episode_ids'] + protected['test_episode_ids']):
        raise ValueError('Critic training leaks into BC holdout')
    atomic_json(out/'split.json', split)
    rows = groups['demo_validation']
    alternative = [0,0,-1,0,0,0]
    old_meta = json.loads((args.baseline_checkpoint/'metadata.json').read_text())
    if old_meta['contract'] != meta['contract']:
        raise ValueError('Baseline contract differs')
    old = create_agent(meta['contract'], old_meta['model'])
    state, _ = restore_snapshot(args.baseline_checkpoint, old.state);old=old.replace(state=state)
    old_values = evaluate_frames(old, rows, alternative)
    old_report = save_framewise(out/'baseline', rows, old_values, dict(
        checkpoint=str(args.baseline_checkpoint.resolve()), checkpoint_sha256=old_meta['state_sha256'],
        policy='sac',hardware_used=False,comparison='Identical observations/actions/step order',
        nll_omitted='Old actor variance was not trained with BC NLL'))
    baseline_terminal = terminal_metrics(old, terminals)
    atomic_json(out/'baseline-terminal.json',baseline_terminal)
    del old
    spec = dict(meta['model'],kind='sac',architecture=SAC_PROFILE,seed=43,sac=dict(
        actor_hidden_dims=[512]*3,actor_lr=LEARNING_RATE,critic_lr=LEARNING_RATE,
        temperature_lr=LEARNING_RATE,temperature_init=.01,initial_std=None,std_max=5.,
        discount=DISCOUNT,tau=.005,target_entropy=-3,bc_actor_weight=0.))
    bc=create_agent(meta['contract'],meta['model'])
    state,_=restore_snapshot(args.bc_checkpoint,bc.state);bc=bc.replace(state=state)
    model=initialize_from_bc(create_agent(meta['contract'],spec),bc,initial_std=None)
    initial=model.state
    assert tree_equal(initial.params['modules_actor'],bc.state.params['modules_actor'])
    assert 'encoder' not in initial.params['modules_critic']
    sampler=BalancedReplaySampler(dict(human=groups['demo_train'],online=groups['failure_train']),BATCH_SIZE,0.)
    milestones=sorted({0,args.steps,*(s for s in [500,1250,2000,5000,10000,20000] if s<=args.steps)})
    config=dict(model=spec,batch_size=BATCH_SIZE,steps=args.steps,milestones=milestones,
        actor_head_frozen=True,temperature_frozen=True,shared_encoder_updated_by_critic=True,
        backup_entropy=False,sampling=sampler.description(),terminal_fraction=0.,seed=43,
        step_definition='one critic optimizer update; actor and temperature never updated',
        current_sac_cta_ratio=2,cta_note='2:1 only applies to joint SAC; this is critic-only pretraining',
        source=str(args.source.resolve()),bc_checkpoint=str(args.bc_checkpoint.resolve()),
        baseline_checkpoint=str(args.baseline_checkpoint.resolve()),
        dataset_counts={k:len(v) for k,v in groups.items()},
        reward='Unchanged source snapshot: demo insertion-prefix terminal1, f-failures terminal0',
        source_files={str(p):file_hash(p) for p in [args.source/'split.json',args.source/'data-audit.json',Path(__file__)]},
        hardware_used=False,deployable=False)
    atomic_json(out/'config.json',config)
    rng=np.random.default_rng(43);counts=Counter();evaluations=[];began=time.monotonic()

    def inspect(step):
        for name in ('actor','temperature'):
            assert tree_equal(initial.opt_states[name],model.state.opt_states[name]),name
        assert tree_equal(initial.params['modules_temperature'],model.state.params['modules_temperature'])
        for key,value in initial.params['modules_actor'].items():
            if key!='encoder':assert tree_equal(value,model.state.params['modules_actor'][key]),key
        values=evaluate_frames(model,rows,alternative)
        values.update(evaluate_likelihood(model,rows))
        result=dict(step=step,terminal=terminal_metrics(model,terminals),
            actor_nll=float(values['actor_nll'].mean()),actor_nll_median=float(np.median(values['actor_nll'])),
            actor_std_mean=float(values['actor_std'].mean()),
            shared_encoder_delta=parameter_delta(initial.params['modules_actor']['encoder'],model.state.params['modules_actor']['encoder']))
        checkpoint=save_snapshot(out/'checkpoints',model.state,dict(model=spec,contract=meta['contract'],
            contract_sha256=digest(meta['contract']),parent=str(args.bc_checkpoint.resolve()),
            diagnostic_only=True,deployable=False,training_config=config,data_split=split,data_rng=rng.bit_generator.state))
        framewise=save_framewise(out/'framewise'/checkpoint.name,rows,values,dict(
            checkpoint=str(checkpoint),checkpoint_sha256=file_hash(checkpoint/'state.msgpack'),policy='sac',
            hardware_used=False,large_action=alternative,shared_encoder_updated_by_critic=True,
            nll_definition='-log pi(recorded action|observation), sum over 6 axes; evaluation mode; boundary clip1e-6'))
        result['my_metrics']=framewise['metrics'];evaluations.append(result)
        atomic_json(out/'evaluation.json',evaluations)
        state,_=restore_snapshot(checkpoint,model.state)
        assert tree_equal(state,model.state)
        print('EVALUATED',step,result,flush=True)

    inspect(0)
    with (out/'metrics.jsonl').open('x') as log:
        for step in range(1,args.steps+1):
            chosen=sampler.sample(rng)
            counts['samples']+=len(chosen)
            counts['terminal_success']+=sum(int(r['dones'] and r['rewards']==1) for r in chosen)
            counts['terminal_failure']+=sum(int(r['dones'] and r['rewards']==0) for r in chosen)
            counts['batches_without_terminal']+=int(not any(r['dones'] for r in chosen))
            model,metrics=model.update(batch(chosen),networks_to_update=frozenset({'critic'}))
            if step%50==0:
                metrics=json_value(jax.device_get(metrics))
                if not all(np.isfinite(np.asarray(x)).all() for x in jax.tree_util.tree_leaves(metrics)):
                    raise FloatingPointError('Nonfinite critic metric')
                log.write(json.dumps(dict(step=step,seconds=time.monotonic()-began,metrics=metrics))+'\n');log.flush()
                atomic_json(out/'progress.json',dict(status='training',step=step,target=args.steps,seconds=time.monotonic()-began))
            if step in milestones:inspect(step)
    for eid,sha in split['commit_sha256'].items():
        assert file_hash(args.buffers/'commits'/(eid+'.json'))==sha,eid
    atomic_json(out/'report.json',dict(status='completed',config=config,evaluation=evaluations,
        baseline=old_report['metrics'],sampling_counts=dict(counts),seconds=time.monotonic()-began,
        hardware_used=False,deployable=False))
    atomic_json(out/'progress.json',dict(status='completed',step=args.steps,target=args.steps))
    print('COMPLETE',out,flush=True)


if __name__=='__main__':
    main()
