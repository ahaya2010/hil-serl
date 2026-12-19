#!/usr/bin/env python3
"""Replay a frozen SAC run, retaining exact sampled transitions and RNG probes.

Offline diagnostics only. Original datasets/checkpoints are read-only. A threshold
crossing is a locator, not proof that that minibatch caused the overall failure.
"""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')

import jax
import numpy as np
from flax.core import freeze
from PIL import Image

from diagnose_luoshi_shared_joint import equal_tree
from luoshi_env.critic_failure_data import load_diagnostic_snapshot
from luoshi_env.episodes import file_hash
from luoshi_env.learning import batch
from luoshi_env.model_inputs import transform_observation
from luoshi_env.policies import create_agent
from luoshi_env.sac_data import BalancedReplaySampler
from serl_launcher.utils.offline_training import restore_snapshot, json_value
from usb_insertion.recording import atomic_json


def transformed(model, data):
    return freeze(dict(data, **{key: transform_observation(data[key], model.inputs,
        model.image_keys) for key in ('observations', 'next_observations')}))


@jax.jit
def probe(core, data):
    obs = data['observations']
    dist = core.forward_policy(obs, train=False)
    actions = dist.mode()
    return dict(q=core.forward_critic(obs, data['actions'], rng=None, train=False),
                mean=actions, std=dist.distribution.stddev(),
                mse=((actions-data['actions'])**2).mean(axis=-1))


@jax.jit
def joint_draw(core, data):
    """Mirror SACAgent.update and apply_loss_fns RNG splitting, without mutation."""
    _, aug_rng = jax.random.split(core.state.rng)
    if core.config.get('augmentation_function') is not None:
        data = core.config['augmentation_function'](data, aug_rng)
    data = data.copy(add_or_replace={'rewards': data['rewards']+core.config['reward_bias']})
    # JAX dict tree leaves: actor, critic, temperature.
    _, actor_rng, critic_rng, _ = jax.random.split(core.state.rng, 4)
    _, policy_rng, sample_rng, q_rng = jax.random.split(actor_rng, 4)
    dist = core.forward_policy(data['observations'], rng=policy_rng)
    actions, logp = dist.sample_and_log_prob(seed=sample_rng)
    q_actor = core.forward_critic(data['observations'], actions, rng=q_rng)
    critic_q_rng, next_rng = jax.random.split(critic_rng)
    next_actions, _ = core._compute_next_actions(data, next_rng)
    next_q = core.forward_target_critic(data['next_observations'], next_actions, rng=critic_q_rng)
    target = data['rewards']+core.config['discount']*data['masks']*next_q.min(axis=0)
    q_recorded = core.forward_critic(data['observations'], data['actions'], rng=critic_q_rng)
    return dict(sample=actions, mean_train=dist.mode(), std_train=dist.distribution.stddev(),
        logp=logp, q_actor=q_actor, q_recorded=q_recorded, td_target=target,
        next_sample=next_actions, augmented_image=data['observations'][core.config['image_keys'][0]])


def refs(rows):
    return [dict(episode=r['infos']['episode_id'], step=int(r['infos']['step']),
                 reward=float(r['rewards']), mask=float(r['masks']), terminal=bool(r['dones']),
                 action=np.asarray(r['actions']).tolist()) for r in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=250)
    parser.add_argument('--zero-actor-update', action='store_true',
                        help='Paired control: same loss RNG/batches, actor optimizer outputs zero')
    args = parser.parse_args()
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=False)
    exp = args.experiment.resolve()
    config = json.loads((exp/'config.json').read_text())
    for path, sha in config['inputs'].items():
        if file_hash(Path(path)) != sha:
            raise ValueError('Original input changed: '+path)
    cp = Path(config['critic_checkpoint'])
    meta = json.loads((cp/'metadata.json').read_text())
    split, groups, terminals, _, _, validation = load_diagnostic_snapshot(
        Path(config['source']), Path(config['buffers']), meta['contract'])
    model = create_agent(meta['contract'], meta['model'])
    state, _ = restore_snapshot(cp, model.state); model = model.replace(state=state)
    del state
    if args.zero_actor_update:
        import optax
        zero = optax.set_to_zero()
        model = model.replace(state=model.state.replace(
            txs={**model.state.txs, 'actor': zero},
            opt_states={**model.state.opt_states, 'actor': zero.init(model.state.params)}))
    rng = np.random.default_rng(); rng.bit_generator.state = meta['data_rng']
    sampler = BalancedReplaySampler(dict(human=groups['demo_train'],online=groups['failure_train']),256,0.)
    # All 13 held-out failure terminals; fixed 64 evenly spaced demo validation probes.
    failure = terminals['failure_validation']
    demos = groups['demo_validation']
    probes = failure+[demos[i] for i in np.linspace(0,len(demos)-1,64,dtype=int)]
    pdata = transformed(model,batch(probes)); nf=len(failure)
    original_metrics = {v['learner_steps']:v['metrics'] for v in
        map(json.loads,(exp/'metrics.jsonl').read_text().splitlines())}
    checks=[]; series=[]; onset=None
    atomic_json(out/'probe-frames.json',refs(probes))
    atomic_json(out/'config.json',dict(source=str(exp),steps=args.steps,threshold='failure terminal mean Q exceeds baseline + 0.05',
        note='Locator only; not a causal test of data quality',
        zero_actor_update=args.zero_actor_update,hardware_used=False))

    def inspect(step, stage):
        values=jax.device_get(probe(model.agent,pdata))
        q=np.asarray(values['q'])[:,:nf]
        row=dict(step=step,stage=stage,failure_q=float(q.mean()),failure_mse=float((q*q).mean()),
            demo_probe_mse=float(np.asarray(values['mse'])[nf:].mean()),
            demo_probe_abs=float(np.abs(values['mean'][nf:]).mean()),
            demo_probe_std=float(np.asarray(values['std'])[nf:].mean()),alpha=float(model.agent.forward_temperature()))
        series.append(row)
        return row

    baseline=inspect(0,'initial')
    with (out/'batches.jsonl').open('x') as manifest, (out/'trajectory.jsonl').open('x') as trajectory:
        trajectory.write(json.dumps(baseline)+'\n')
        for step in range(1,args.steps+1):
            selected1=sampler.sample(rng); data1=batch(selected1)
            pre=model
            model, metrics1=model.update(data1,networks_to_update=frozenset({'critic'}))
            mid=inspect(step,'critic_only')
            selected2=sampler.sample(rng); data2=batch(selected2)
            before_joint=model
            draws=jax.device_get(joint_draw(model.agent,transformed(model,data2)))
            augmented=draws.pop('augmented_image')
            model, metrics=model.update(data2,networks_to_update=frozenset({'actor','critic','temperature'}))
            post=inspect(step,'joint')
            entropy=float(-np.asarray(draws['logp']).mean())
            actor_loss=float(-(np.asarray(draws['q_actor']).mean(axis=0)-mid['alpha']*draws['logp']).mean())
            expected=jax.device_get(metrics)
            if not np.isclose(entropy,float(expected['actor']['entropy']),atol=2e-4,rtol=1e-5):
                raise AssertionError('Reconstructed actual policy samples differ from update entropy')
            record=dict(step=step,critic_only=refs(selected1),joint=refs(selected2),
                entropy=entropy,actor_loss=actor_loss,recorded_q_mean=float(draws['q_recorded'].mean()),
                target_q_mean=float(draws['td_target'].mean()),sample_abs=float(np.abs(draws['sample']).mean()),
                mean_train_abs=float(np.abs(draws['mean_train']).mean()),std_train_mean=float(draws['std_train'].mean()),
                terminal_count=int(sum(r['dones'] for r in selected1+selected2)))
            manifest.write(json.dumps(record)+'\n');manifest.flush()
            for point in (mid,post):trajectory.write(json.dumps(point)+'\n')
            trajectory.flush()
            (out/'draws').mkdir(exist_ok=True)
            np.savez_compressed(out/'draws'/f'{step:04d}.npz',**draws)
            crossing=onset is None and max(mid['failure_q'],post['failure_q'])>baseline['failure_q']+.05
            if crossing:onset=step
            if (step in (1,2,3,5,10) or crossing) and not args.zero_actor_update:
                folder=out/f'batch-{step:04d}';folder.mkdir()
                atomic_json(folder/'rows.json',record)
                for stage,rows in (('critic_only',selected1),('joint',selected2)):
                    for i,row in enumerate(rows):
                        Image.fromarray(np.asarray(row['observations'][model.image_keys[0]])[-1].astype(np.uint8)).save(folder/f'{stage}-{i:03d}.png')
                # Compare the SAME current observations before/after both updates.
                td=transformed(model,data2)
                comparisons={}
                for label,instance in (('before',pre),('after_critic',before_joint),('after_joint',model)):
                    comparisons.update({label+'_'+k:np.asarray(v) for k,v in jax.device_get(probe(instance.agent,td)).items()})
                np.savez_compressed(folder/'same-frame-before-after.npz',**comparisons)
                for i in range(len(selected2)):
                    im=np.asarray(augmented[i]);im=im[-1] if im.ndim==4 else im
                    Image.fromarray(im.astype(np.uint8)).save(folder/f'augmented-{i:03d}.png')
            if step in original_metrics and not args.zero_actor_update:
                actual=json_value(expected);actual.update(critic_updates=2,actor_updates=1,temperature_updates=1);actual['critic_only_loss']=float(metrics1['critic']['critic_loss'])
                errors={}
                def compare(a,b,path=''):
                    for k,v in b.items():
                        if isinstance(v,dict):compare(a[k],v,path+k+'.')
                        else:errors[path+k]=abs(float(a[k])-float(v))
                compare(actual,original_metrics[step])
                checks.append(dict(step=step,max_metric_error=max(errors.values()),errors=errors))
            if step==1 or step%10==0 or crossing:
                print('STEP',step,'failure_Q',post['failure_q'],'MSE',post['demo_probe_mse'],'onset',onset,flush=True)
            atomic_json(out/'progress.json',dict(step=step,target=args.steps,onset=onset))
    comparison={}
    saved=exp/'checkpoints'/f'step_{20000+2*args.steps:08d}'
    if saved.exists() and not args.zero_actor_update:
        original,original_meta=restore_snapshot(saved,model.state)
        comparison['data_rng_equal']=original_meta['data_rng']==rng.bit_generator.state
        comparison['jax_rng_equal']=np.array_equal(np.asarray(original.rng),np.asarray(model.state.rng))
        comparison['parameters_bitwise_equal']=equal_tree(original.params,model.state.params)
        comparison['max_parameter_abs_difference']=max(float(np.max(np.abs(np.asarray(a)-np.asarray(b))))
            for a,b in zip(jax.tree_util.tree_leaves(original.params),jax.tree_util.tree_leaves(model.state.params)))
    atomic_json(out/'report.json',dict(status='completed',onset=onset,baseline=baseline,final=series[-1],
        log_comparisons=checks,checkpoint_comparison=comparison,
        zero_actor_update=args.zero_actor_update,hardware_used=False))
    print('COMPLETED',out,comparison,flush=True)


if __name__=='__main__':
    main()
