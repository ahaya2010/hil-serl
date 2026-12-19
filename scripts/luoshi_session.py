#!/usr/bin/env python3
"""Common configured robot sessions: record, verify, train and checkpoint rollout."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
for package in ('serl_robot_infra','serl_launcher','examples'):
    sys.path.insert(0,str(ROOT/package))
os.environ['PYTHONDONTWRITEBYTECODE']='1'
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')

from luoshi_env.session_config import load, deployment, contract
from usb_insertion.recording import atomic_json
from usb_insertion.session_lock import hardware_session
from luoshi_env.episode_upload import add_upload_arguments, validate_upload_arguments


def gripper(args,config):
    from luoshi_env.tool_io import WristGripper
    arms,_=deployment(config,'live')
    if args.arm not in arms or not arms[args.arm]['gripper']:
        raise ValueError('Select an arm with a configured gripper')
    spec=arms[args.arm]
    args.output.mkdir(parents=True,exist_ok=False)
    os.chdir(args.output)
    sys.path.insert(0,str(args.sdk_root.resolve()))
    from Release.linux import xCoreSDK_python as sdk
    token=hashlib.sha256(spec['host'].encode()).hexdigest()[:24]
    result=dict(arm=args.arm,operation=args.operation)
    with hardware_session(Path('/tmp')/('luoshi-capture-'+token+'.lock')):
        robot=sdk.ArRobot();connected=False
        try:
            robot.connectToRobot(spec['host'],spec['local']);connected=True
            tool=WristGripper(sdk,robot,spec['gripper'])
            result['before']=tool.read_state()
            if args.operation!='status':
                result['request']=tool.set_target(1000 if args.operation=='open' else 0)
                time.sleep(.1)
                result['after']=tool.read_state()
            result['status']='transaction_completed'
        finally:
            if connected:
                ec={};robot.disconnectFromRobot(ec)
                result['disconnect_confirmed']=ec.get('ec')==0
                if not result['disconnect_confirmed']:
                    result['status']='failed'
                    result['error']='SDK disconnect: '+str(ec)
            atomic_json(args.output/'report.json',result)
    print(result)
    return 0 if result.get('status')=='transaction_completed' else 1


def main():
    if sys.argv[1:2] == ['review']:
        from luoshi_env.curation import main as review
        review(sys.argv[2:])
        return 0
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    sub.add_parser('review', help='List, relabel or exclude episodes into a new replay snapshot')
    for command in ('check','record','reset','gripper'):
        p=sub.add_parser(command)
        p.add_argument('--config',type=Path,required=True)
        p.add_argument('--sdk-root',type=Path,default=ROOT/'xcore/xcoresdk_python-v0.7.1.ar_6')
        if command!='gripper':
            p.add_argument('--backend',choices=('synthetic','shadow','live'),default='synthetic')
        if command!='check':
            p.add_argument('--output',type=Path,required=True)
            p.add_argument('--execute',action='store_true')
        if command in ('record','reset'):
            p.add_argument('--mode',choices=('demo','online'),default='demo')
            p.add_argument('--policy',choices=('none','hold','checkpoint'))
            p.add_argument('--checkpoint',type=Path)
            p.add_argument('--allow-experimental-policy', action='store_true',
                           help='Explicit supervised trial of an offline experimental policy; use manual outcome labels')
            p.add_argument('--policy-sampling', choices=('deterministic','stochastic'), default='deterministic',
                           help='SAC exploration is explicit; BC remains deterministic')
            p.add_argument('--policy-seed', type=int)
            p.add_argument('--policy-speed-scale', type=float, default=1.,
                           help='Policy translation/rotation execution multiplier in (0,1]; human/reset unchanged')
            p.add_argument('--buffers',type=Path)
            p.add_argument('--persistent-capture', action=argparse.BooleanOptionalAction, default=False,
                           help='Keep robot enabled between episodes; independent bounded disk process')
            p.add_argument('--seconds',type=float,default=120)
            p.add_argument('--scripted',action='store_true')
            p.add_argument('--ending',choices=('success','failure','aborted'),default='success')
            p.add_argument('--mouse-path')
            p.add_argument('--preview-camera', help='Mirror an existing camera; no second SDK connection')
            p.add_argument('--preview-port', type=int, default=39206)
            p.add_argument('--evaluation', action='store_true',
                           help='Record policy trial metrics; c=first contact, i=insertion starts')
            p.add_argument('--reward-acceptance', type=Path,
                           help='Passed insertion visual-reward acceptance JSON; success ends this episode')
            p.add_argument('--compress-raw', action='store_true',
                           help='Losslessly compress raw frames after workers stop and export finishes')
            if command == 'record':
                p.add_argument('--learner-output', type=Path,
                               help='Learner ready.json directory; update policy between continuous trials')
                p.add_argument('--learner-host', default='127.0.0.1')
                add_upload_arguments(p)
                p.add_argument('--reset-after-trial', action='store_true',
                               help='After clean y perform configured reset; f/x requires r confirmation; separate from task')
                p.add_argument('--reset-seconds', type=float, default=15)
                p.add_argument('--continuous', action='store_true',
                               help='Repeat reset-enabled rollout in one process; --output is the trial root')
                p.add_argument('--max-episodes', type=int, default=0,
                               help='Continuous rollout count; 0 until q/error')
        elif command=='gripper':
            p.add_argument('--arm',required=True)
            p.add_argument('--operation',choices=('status','open','close'),default='status')
    p=sub.add_parser('verify')
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--buffers',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--allow-synthetic',action='store_true')
    p=sub.add_parser('train')
    p.add_argument('--buffers',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--algorithm',choices=('bc','sac'),required=True)
    p.add_argument('--encoder',choices=('small-cnn','resnet','resnet-pretrained'))
    p.add_argument('--updates',type=int,default=2000)
    p.add_argument('--batch-size',type=int,default=256)
    p.add_argument('--checkpoint-period',type=int,default=500)
    p.add_argument('--seed',type=int,default=42)
    restore = p.add_mutually_exclusive_group()
    restore.add_argument('--resume',type=Path)
    restore.add_argument('--initialize-from',type=Path,help='BC parameters/input statistics only; fresh optimizer and step zero')
    p.add_argument('--corrections',type=Path,help='Reviewed human step ranges, pinned to committed complete online episodes')
    p.add_argument('--correction-fraction',type=float,help='BC minibatch correction fraction; default .25 with review, otherwise zero')
    p.add_argument('--validation-episode',action='append')
    p.add_argument('--split',type=Path,help='Frozen train/validation/test episode manifest; test never loaded by training')
    p.add_argument('--state-input',choices=('full','no-dq'),help='BC input selection with train-only normalization')
    p.add_argument('--image-keys', nargs='+', help='BC/SAC model cameras, e.g. wrist_left; default all recorded cameras')
    p.add_argument('--vision',choices=('both','none'),help='both enables the selected --image-keys cameras; none uses constant-image diagnostic inputs')
    p.add_argument('--learning-rate',type=float,help='BC Adam learning rate, persisted in checkpoint')
    p.add_argument('--visual-history',type=int,help='BC causal RGB history length (1..32); state remains current only')
    p.add_argument('--allow-synthetic',action='store_true')
    args=parser.parse_args()
    validate_upload_arguments(parser, args)
    if getattr(args, 'persistent_capture', False) and not (args.command == 'record'
            and getattr(args, 'continuous', False) and getattr(args, 'reset_after_trial', False)):
        parser.error('--persistent-capture requires continuous reset-enabled rollout')
    for name in ('output','buffers'):
        path=getattr(args,name,None)
        if path is not None:
            path=path.resolve();setattr(args,name,path)
            if path==ROOT/'xcore' or ROOT/'xcore' in path.parents:
                parser.error('Output must be outside xcore')
    if args.command=='verify':
        from luoshi_env.verification import verify
        return verify(args.run,args.buffers,args.output,args.allow_synthetic)
    if args.command=='train':
        if min(args.updates,args.batch_size,args.checkpoint_period)<1:
            parser.error('Positive updates, batch-size and checkpoint-period required')
        from luoshi_env.learning import train
        return train(args)
    config=load(args.config)
    args.sdk_root=args.sdk_root.resolve()
    if args.command=='check':
        arms,cameras=deployment(config,args.backend)
        print(json.dumps(contract(config,args.backend,arms,cameras),indent=2));return 0
    if args.command=='gripper':
        if args.operation!='status' and not args.execute:
            parser.error('Gripper movement requires --execute')
        return gripper(args,config)
    args.purpose = 'reset' if args.command == 'reset' else 'task'
    if getattr(args, 'learner_output', None):
        if (not args.continuous or not args.reset_after_trial or args.mode != 'online'
                or not args.buffers or args.reward_acceptance):
            parser.error('Learner rollout requires continuous online reset trials with replay and manual outcomes')
        from luoshi_env.rollout_learner import prepare_learner_args
        prepare_learner_args(args)
    if args.allow_experimental_policy and (args.command != 'record' or args.mode != 'online'
            or args.checkpoint is None or args.reward_acceptance is not None):
        parser.error('Experimental policy trial requires record --mode online --checkpoint and manual outcomes (no --reward-acceptance)')
    if args.purpose == 'reset':
        if (args.buffers or args.checkpoint or args.reward_acceptance or args.policy not in (None, 'hold')
                or args.policy_sampling != 'deterministic'):
            parser.error('Reset is separate: no replay, checkpoint or reward; use r, then q')
        args.mode, args.policy = 'online', 'hold'
    if args.backend=='live' and (not args.execute or args.scripted):
        parser.error('Live requires --execute and human input')
    if args.scripted and args.backend!='synthetic':
        parser.error('Scripted input is only available for synthetic sessions')
    if args.policy is None:
        args.policy='checkpoint' if args.checkpoint else ('none' if args.mode=='demo' else None)
    if args.policy is None or (args.mode=='online' and args.policy=='none'):
        parser.error('Online requires --checkpoint PATH or explicit --policy hold')
    if args.mode=='demo' and args.policy!='none':
        parser.error('Demo uses human control; select online for policy rollout')
    if not 0<args.seconds<float('inf'):
        parser.error('seconds must be finite and positive')
    if getattr(args, 'continuous', False):
        if not args.reset_after_trial or args.max_episodes < 0:
            parser.error('Continuous rollout requires --reset-after-trial and nonnegative --max-episodes')
        if args.scripted and not args.max_episodes:
            parser.error('Scripted continuous rollout requires finite --max-episodes')
        from luoshi_env.rollout_reset import continuous_rollout
        return continuous_rollout(args, config)
    if getattr(args, 'reset_after_trial', False):
        from luoshi_env.rollout_reset import record_with_reset
        return record_with_reset(args, config)
    from luoshi_env.session import record
    return record(args,config)


if __name__=='__main__':
    raise SystemExit(main())
