#!/usr/bin/env python3
"""Persistent real-world Actor: operator-paced episodes, concurrent SAC Learner."""
import argparse
import copy
from datetime import datetime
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
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--learner-output',type=Path,required=True,help='Shared filesystem Learner directory containing ready.json')
    p.add_argument('--buffers',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True,help='Actor receipt/outbox directory; reusable after reconnect')
    p.add_argument('--run-root',type=Path,required=True,help='Existing v4 root where online-insertion-* and reset-* episodes are saved')
    p.add_argument('--reward-acceptance',type=Path,help='Default: the Learner ready.json reward acceptance')
    p.add_argument('--execute',action='store_true')
    p.add_argument('--seconds',type=float,default=120)
    p.add_argument('--policy-sampling',choices=('deterministic','stochastic'),default='stochastic',
                   help='SAC collection explores stochastically; fixed-checkpoint rollout remains deterministic')
    p.add_argument('--policy-seed',type=int)
    p.add_argument('--sdk-root',type=Path,default=ROOT/'xcore/xcoresdk_python-v0.7.1.ar_6')
    p.add_argument('--mouse-path')
    p.add_argument('--preview-camera', help='Mirror a configured camera through the persistent preview service')
    p.add_argument('--preview-port', type=int, default=39206)
    p.add_argument('--compress-raw',action='store_true',help='Losslessly compress after device cleanup, before the next episode')
    args=p.parse_args()
    if not args.execute or not 0<args.seconds<float('inf'):
        p.error('Live Actor requires --execute and positive seconds')
    from luoshi_env.session_config import load,deployment,contract
    from luoshi_env.policies import CheckpointPolicy
    from luoshi_env.reward_inference import load_acceptance,VisualInsertionModel
    from luoshi_env.actor_learner import ActorClient,protocol
    from luoshi_env.session import record
    from usb_insertion.recording import atomic_json
    config=load(args.config)
    arms,cameras=deployment(config,'live');task=contract(config,'live',arms,cameras)
    ready=json.loads((args.learner_output/'ready.json').read_text())
    args.reward_acceptance=args.reward_acceptance or Path(ready['reward_acceptance'])
    acceptance=load_acceptance(args.reward_acceptance,task)
    if Path(ready['buffers']).resolve()!=args.buffers.resolve():
        raise ValueError('Actor and Learner must use the same shared replay')
    policy=CheckpointPolicy(ready['checkpoint'],task,args.policy_sampling,args.policy_seed)
    if policy.info['kind']!='sac':
        raise ValueError('Actor-Learner requires Learner-created SAC initialization, not a BC distribution')
    identity=protocol(policy.metadata['model'],task,acceptance['checkpoint_sha256'])
    if identity!=ready['identity']:
        raise ValueError('Actor/Learner or reward contract differs')
    policy.warmup()
    reward=VisualInsertionModel(acceptance['checkpoint'],task)
    args.output.mkdir(parents=True,exist_ok=True)
    client=ActorClient(identity,args.output,port=ready['trainer_port'],broadcast_port=ready['broadcast_port'])
    try:
        while True:
            print('数据传输：'+str(client.flush()),flush=True)
            print('Learner 最近回合核验：'+str(client.status()),flush=True)
            operation=input('回车开始下一插入回合；r 独立复位；q 退出 Actor：').strip().lower()
            if operation=='q':break
            if operation not in ('','r'):continue
            run_args=copy.copy(args)
            run_args.backend='live';run_args.mode='online';run_args.scripted=False
            run_args.ending='success'
            suffix=datetime.now().strftime('%Y%m%d-%H%M%S-%f')
            run_args.output=args.run_root/(('reset-' if operation=='r' else 'online-insertion-')+suffix)
            if operation=='r':
                run_args.purpose='reset';run_args.policy='hold';run_args.checkpoint=None
                run_args.buffers=None;run_args.reward_acceptance=None;run_args.policy_sampling='deterministic'
                result=record(run_args,config)
            else:
                client.fetch()
                client.apply_pending(policy)
                policy.warmup_loaded()
                run_args.purpose='task';run_args.policy='checkpoint';run_args.checkpoint=Path(ready['checkpoint'])
                result=record(run_args,config,policy=policy,reward_model=reward)
                report=json.loads((run_args.output/'report.json').read_text())
                if report['status']=='passed' and report['outcome'] in ('success','failure') and report['export_committed']:
                    client.enqueue(args.buffers,run_args.output.name)
                    atomic_json(args.output/'transfer-status.json',client.flush())
            if result:
                print('本回合异常，Actor 停止；请先检查 report 与设备退出状态。',flush=True)
                return result
    finally:
        client.close()


if __name__=='__main__':
    raise SystemExit(main())
