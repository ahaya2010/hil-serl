#!/usr/bin/env python3
"""Check actual BC transfer, update isolation and checkpoint reload, offline."""
import argparse,json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
for p in ('serl_robot_infra','serl_launcher'):sys.path.insert(0,str(ROOT/p))
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--buffers',type=Path,required=True)
    p.add_argument('--audit',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    import numpy as np
    import jax
    from luoshi_env.policies import create_agent,CheckpointPolicy
    from luoshi_env.sac_agent import initialize_from_bc
    from luoshi_env.model_inputs import history_records, actionable_records
    from luoshi_env.model_cameras import policy_image_keys
    from luoshi_env.episodes import read_buffers,file_hash
    from luoshi_env.learning import batch
    from serl_launcher.utils.offline_training import restore_snapshot,save_snapshot,tree_equal,parameter_delta,json_value
    from usb_insertion.recording import atomic_json
    m=json.loads((a.checkpoint/'metadata.json').read_text());task=m['contract']
    r=next(x for x in json.loads(a.audit.read_text())['results'] if x['eligible'])
    if file_hash(a.buffers/'commits'/(r['episode_id']+'.json'))!=r['commit_sha256']:raise ValueError('Audit commit changed')
    rows=read_buffers(a.buffers,episode_ids={r['episode_id']})['buffer']
    history = m['model']['inputs']['visual_history']
    image_keys = policy_image_keys(task, m['model'])
    rows=actionable_records(history_records(rows,history,image_keys))
    idx=np.linspace(0,len(rows)-1,8,dtype=int);b=batch([rows[i] for i in idx])
    bc=create_agent(task,m['model']);state,_=restore_snapshot(a.checkpoint,bc.state);bc=bc.replace(state=state)
    model=dict(m['model'],kind='sac',architecture='bc-initialized-sac-v1',sac=dict(actor_lr=1e-5,critic_lr=3e-4,
        temperature_lr=1e-5,temperature_init=.01,discount=.995,tau=.005,target_entropy=-task['action_shape'][0]/2))
    sac=initialize_from_bc(create_agent(task,model),bc);initial=sac.state.params
    parity=float(np.max(np.abs(np.asarray(bc.sample_actions(b['observations'],argmax=True))-np.asarray(sac.sample_actions(b['observations'],argmax=True)))))
    if parity>1e-6:raise AssertionError('BC/SAC parity failed')
    sac,metrics=sac.update(b,networks_to_update=frozenset(['critic']))
    warmup_delta=parameter_delta(initial['modules_actor'],sac.state.params['modules_actor'])
    if warmup_delta:raise AssertionError('Critic warmup mutated actor')
    sac,metrics=sac.update(b)
    if not all(np.isfinite(np.asarray(v)).all() for v in jax.tree_util.tree_leaves(metrics)):raise AssertionError('Nonfinite SAC metrics')
    a.output.mkdir(parents=True,exist_ok=False)
    saved=save_snapshot(a.output/'checkpoints',sac.state,dict(model=model,contract=task,contract_sha256=m['contract_sha256']))
    restored,_=restore_snapshot(saved,sac.state)
    if not tree_equal(restored,sac.state):raise AssertionError('Roundtrip mismatch')
    policy=CheckpointPolicy(saved,task);policy.warmup()
    expected=np.asarray(sac.sample_actions(rows[0]['observations'],argmax=True))
    actual=policy.propose(rows[0]['observations'])
    error=float(np.max(np.abs(expected-actual)))
    if error>1e-6:raise AssertionError('Common rollout loader differs')
    report=dict(status='passed',bc_checkpoint=str(a.checkpoint.resolve()),source_episode=r['episode_id'],
        actual_history_frames=history,image_keys=list(image_keys),bc_sac_action_error=parity,critic_warmup_actor_change=warmup_delta,
        actor_update_change=parameter_delta(initial['modules_actor'],sac.state.params['modules_actor']),
        critic_update_change=parameter_delta(initial['modules_critic'],sac.state.params['modules_critic']),
        common_rollout_loader_error=error,restore_verified=True,hardware_connected=False,
        training_quality_established=False,metrics=json_value(metrics))
    atomic_json(a.output/'report.json',report);print(report,flush=True)

if __name__=='__main__':main()
