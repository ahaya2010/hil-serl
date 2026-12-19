#!/usr/bin/env python3
"""Read-only audit of actual failure actions, bootstrap targets and OOD ranking."""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')

import jax
import jax.numpy as jnp
import numpy as np
from flax.core import freeze

from luoshi_env.critic_failure_data import load_rows, prepare_rows
from luoshi_env.learning import batch
from luoshi_env.model_inputs import transform_observation
from luoshi_env.policies import create_agent
from serl_launcher.utils.offline_training import restore_snapshot, write_json


@jax.jit
def infer(core, data, key):
    q = core.forward_critic(data['observations'], data['actions'], None, train=False)
    def one(rng):
        rng, action_key = jax.random.split(rng)
        a, _ = core._compute_next_actions(data, action_key)
        nxt = core.forward_target_critic(data['next_observations'], a, rng).min(0)
        return data['rewards'] + core.config['discount'] * data['masks'] * nxt
    targets = jax.vmap(one)(jax.random.split(key, 4))
    bc = core.forward_policy(data['observations'], train=False).mode()
    bc_q = core.forward_critic(data['observations'], bc, None, train=False)
    return q, targets, bc_q


def statistics(mask, actions, dones, q, targets, bcq):
    n = int(mask.sum())
    if not n:
        return dict(n=0)
    meanq = q.mean(0)
    target = targets.mean(0)
    return dict(n=n, terminal_count=int(dones[mask].sum()),
                q_mean=float(meanq[mask].mean()), q_min=float(meanq[mask].min()),
                q_max=float(meanq[mask].max()), q_positive_fraction=float((meanq[mask]>0).mean()),
                target_mean=float(target[mask].mean()), target_abs_over_001=float((abs(target[mask])>.01).mean()),
                mse_vs_td_target=float(np.mean((q[:,mask]-target[mask])**2)),
                mse_vs_zero_mc_return=float(np.mean(q[:,mask]**2)),
                recorded_minus_bc_q=float((meanq[mask]-bcq.mean(0)[mask]).mean()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--buffers', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    split = json.loads((args.run/'split.json').read_text())
    cp = args.run/'checkpoints/step_00020000'
    metadata = json.loads((cp/'metadata.json').read_text())
    model = create_agent(metadata['contract'], metadata['model'])
    state, _ = restore_snapshot(cp, model.state)
    model = model.replace(state=state)
    all_actions, all_dones, all_groups, all_info, all_q, all_targets, all_bc = [], [], [], [], [], [], []
    for group in ('failure_train','failure_validation'):
        for eid in split['groups'][group]:
            _, raw = load_rows(args.buffers, eid, split['commit_sha256'][eid], metadata['contract'])
            rows = prepare_rows(raw, dict(eligible=True,stop_exclusive=len(raw),outcome='failure',
                reward_source='operator_confirmed_failure_diagnostic'), split['training_ranges'])
            for start in range(0,len(rows),32):
                chunk = rows[start:start+32]
                b = batch(chunk+[chunk[-1]]*(32-len(chunk)))
                b = b.copy(add_or_replace={k:freeze(transform_observation(b[k],model.inputs,model.image_keys))
                                          for k in ('observations','next_observations')})
                q, target, bcq = infer(model.agent,b,jax.random.PRNGKey(len(all_info)+start))
                all_q.append(np.asarray(q)[:,:len(chunk)])
                all_targets.append(np.asarray(target)[:,:len(chunk)])
                all_bc.append(np.asarray(bcq)[:,:len(chunk)])
            all_actions.extend(r['actions'] for r in rows)
            all_dones.extend(r['dones'] for r in rows)
            all_groups.extend([group]*len(rows))
            all_info.extend(dict(episode=eid,step=r['infos']['step'],raw_steps_to_end=len(raw)-1-r['infos']['step']) for r in rows)
            print('SCORED',eid,len(rows),flush=True)
    a=np.asarray(all_actions);done=np.asarray(all_dones,dtype=bool);groups=np.asarray(all_groups)
    q=np.concatenate(all_q,axis=1);t=np.concatenate(all_targets,axis=1);bq=np.concatenate(all_bc,axis=1)
    assert all(np.isfinite(x).all() for x in (a,q,t,bq))
    magnitude=np.max(abs(a),axis=1)
    report={}
    for group in ('failure_train','failure_validation'):
        gm=groups==group
        report[group]={}
        for name,mask in [('all',gm),('terminal',gm&done),('process',gm&~done),
                          ('large_ge_05',gm&(magnitude>=.5)),
                          ('large_ge_05_terminal',gm&done&(magnitude>=.5)),
                          ('large_ge_05_process',gm&~done&(magnitude>=.5)),
                          ('active_ge_01',gm&(magnitude>=.1))]:
            report[group][name]=statistics(mask,a,done,q,t,bq)
        report[group]['action_min']=a[gm].min(0).tolist()
        report[group]['action_max']=a[gm].max(0).tolist()
    # Also extract the actual expert-training action range, after the same prefix.
    source=Path(metadata['training_config']['source'])
    prefixes=json.loads((source/'inputs/prefixes.json').read_text())['episodes']
    expert_actions=[]
    for eid in split['groups']['demo_train']:
        _, raw=load_rows(args.buffers,eid,split['commit_sha256'][eid],metadata['contract'])
        rows=prepare_rows(raw,prefixes[eid],split['training_ranges'],expert=True)
        expert_actions.extend(r['actions'] for r in rows)
    train_a=np.concatenate([np.asarray(expert_actions),a[groups=='failure_train']])
    samples=json.loads((args.run/'candidate-samples.json').read_text())
    names=['recorded','bc5500','zero','bc_x2','bc_x4','bc_reversed']
    names += [f'axis{axis}_{sign:+d}_{amplitude}' for amplitude in (.5,1.) for axis in range(6) for sign in (-1,1)]
    candidate=np.load(args.run/'candidate-actions.npz')['actions']
    scores=np.load(args.run/'scores-20000.npz')['q']
    mask=np.array([s['group']=='failure_validation' and not s['terminal'] for s in samples])
    comparisons={}
    for name in ('bc_x4','axis0_+1_0.5','axis2_-1_1.0','axis5_+1_0.5'):
        index=names.index(name);acts=candidate[index,mask]
        nearest=[]
        for action in acts:
            nearest.append(float(np.linalg.norm(train_a-action,axis=1).min()))
        comparisons[name]=dict(
            q_mean=float(scores[index,:,mask].mean()),
            gap_vs_bc=float((scores[index].mean(0)[mask]-scores[1].mean(0)[mask]).mean()),
            mean_nearest_training_action_l2=float(np.mean(nearest)),min_nearest_training_action_l2=float(min(nearest)),
            outside_component_range_count=int(np.any((acts<train_a.min(0))|(acts>train_a.max(0)),axis=1).sum()))
    payload=dict(status='completed',checkpoint=str(cp.resolve()),groups=report,
        actual_failure_steps=len(a),candidate_comparison=comparisons,
        train_action_min=train_a.min(0).tolist(),train_action_max=train_a.max(0).tolist(),
        failure_rewards_all_zero=True,bootstrap_entropy=False,discount=.995,
        td_recomputation='At fixed 20k checkpoint; four stochastic BC next-action draws including normal policy dropout, no image crop augmentation; not historical update targets.',
        counterfactual_warning='Nearest action ignores observation; absence within global action range is sufficient for lack of exact action support, presence is not conditional support.',
        source_modified=False,training_performed=False)
    write_json(out/'report.json',payload)
    write_json(out/'samples.json',all_info)
    np.savez_compressed(out/'failure-q.npz',actions=a,dones=done,groups=groups,q=q,targets=t,bc_q=bq)
    print(json.dumps(payload,indent=2),flush=True)


if __name__=='__main__':
    main()
