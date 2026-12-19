#!/usr/bin/env python3
"""Launch bounded MuJoCo RLPD processes and retain acknowledged recovery points."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,indent=2)+'\n')
    temporary.replace(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase',choices=['rl-smoke'],default='rl-smoke')
    p.add_argument('--exp-name',choices=['nubelax_sim','usb_dual_online'],default='nubelax_sim')
    p.add_argument('--demo-path',type=Path,required=True)
    p.add_argument('--task-config', type=Path)
    p.add_argument('--reset-distribution', choices=['original', 'recovery'], default='original')
    p.add_argument('--prefill-recovery-replay', action='store_true')
    p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--reward-mode',choices=['oracle'],default='oracle')
    p.add_argument('--intervention',choices=['none','scripted','keyboard'],default='scripted')
    p.add_argument('--keyboard-test', action='store_true', help='Synthetic window input test; NOT human evidence.')
    p.add_argument('--keyboard-mode', choices=['hold', 'mouse'], default='hold',
                   help='USB mouse target preview and pose following; Tab explicitly switches to SAC')
    p.add_argument('--mouse-scene', choices=['original', 'offset'], default='original',
                   help='Offset practice starts 12-18 mm sideways and allows longer manual episodes')
    p.add_argument('--keyboard-test-lifecycle', action='store_true', help='Also inject focus/pause/reset/early exit in synthetic test.')
    p.add_argument('--session-timeout', type=float, default=7200, help='Joint training session wall-time limit.')
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--reset-seed-base',type=int,default=1900000000)
    p.add_argument('--actor-steps',type=int,default=10000,help='Cumulative transition target, also on resume.')
    p.add_argument('--learner-iterations',type=int,default=1000,help='Cumulative outer update target.')
    p.add_argument('--min-wall-seconds',type=float,default=300)
    p.add_argument('--training-starts',type=int,default=1000)
    p.add_argument('--buffer-period',type=int,default=1000)
    p.add_argument('--batch-size',type=int,default=16)
    p.add_argument('--resume-from',type=Path)
    p.add_argument('--handoff-to-keyboard', action='store_true',
                   help='Continue a scripted/uncorrected checkpoint with real human keyboard correction')
    p.add_argument('--interrupt-after',type=int,help='Fault injection: SIGKILL actor after this many new transitions.')
    args=p.parse_args()
    if args.keyboard_test and args.intervention != 'keyboard':
        p.error('--keyboard-test requires --intervention keyboard')
    if args.keyboard_mode == 'mouse' and (args.intervention != 'keyboard' or args.exp_name != 'usb_dual_online'):
        p.error('--keyboard-mode mouse requires the USB intervention experiment')
    if args.keyboard_test_lifecycle and not args.keyboard_test:
        p.error('--keyboard-test-lifecycle requires --keyboard-test')
    if args.handoff_to_keyboard and (not args.resume_from or args.intervention != 'keyboard' or args.keyboard_test):
        p.error('--handoff-to-keyboard requires --resume-from and real --intervention keyboard')
    if (args.batch_size<2 or args.batch_size%2 or args.min_wall_seconds<0 or
            args.buffer_period<1 or args.buffer_period>1000 or args.training_starts<1):
        p.error('Invalid batch, pacing, warmup or checkpoint period')
    demo=args.demo_path.resolve()
    dataset=json.loads((demo.parent/'manifest.json').read_text())
    exports=dataset['bc_exports']['train']
    if dataset['status']!='passed' or exports['file']!=demo.name or exports['sha256']!=sha256(demo):
        raise ValueError('Require the verified training split demonstration export')
    task_path=ROOT/'configs'/('sim_usb_dual.json' if args.exp_name == 'usb_dual_online' else 'sim_p2_l1.json')
    if args.task_config:
        if args.exp_name != 'usb_dual_online':
            p.error('--task-config is supported for usb_dual_online')
        task_path = args.task_config.resolve()
    if args.reset_distribution == 'recovery' and args.exp_name != 'usb_dual_online':
        p.error('Recovery resets require usb_dual_online')
    if dataset['config_sha256']!=sha256(task_path):
        raise ValueError('Demonstration physics/task config differs')
    if args.exp_name == 'usb_dual_online' and set(dataset.get('target_ports', [r.get('port') for r in dataset.get('episodes', [])])) != {'A','B'}:
        raise ValueError('USB online training requires verified demonstrations from both stations')
    parent=None
    if args.resume_from:
        parent=json.loads((args.resume_from/'commit.json').read_text())
    start_steps=parent['actor_steps'] if parent else 0
    start_updates=parent['updates'] if parent else 0
    if (args.actor_steps<=max(start_steps,args.training_starts) or
            args.learner_iterations<=start_updates):
        p.error('Targets must exceed committed counters and warmup')
    # Check all existing dataset seed manifests, including reserved test seeds.
    reserved={r['seed'] for r in dataset.get('episodes', []) if 'seed' in r}
    for path in (ROOT/'runs').rglob('seed_manifest.json'):
        saved=json.loads(path.read_text())
        for key in ('gate','collection_attempts','reserved_final_evaluation'):
            values=saved.get(key,[])
            if isinstance(values,list) and all(isinstance(v,int) for v in values):
                reserved.update(values)
    # Include the P4 explicitly frozen evaluation lists.
    for path in (ROOT/'runs/p4-fix').glob('*seeds*.json'):
        reserved.update(json.loads(path.read_text()).get('seeds',[]))
    if reserved & set(range(args.reset_seed_base,args.reset_seed_base+args.actor_steps+1)):
        raise ValueError('Online seed range overlaps recorded development/evaluation seeds')
    root=args.run_dir.resolve()
    root.mkdir(parents=True,exist_ok=False)
    sockets=[socket.socket(),socket.socket()]
    for sock in sockets:
        sock.bind(('127.0.0.1',0))
    ports=[sock.getsockname()[1] for sock in sockets]
    for sock in sockets:
        sock.close()
    config=dict(run_dir=str(root),demo_path=str(demo),demo_sha256=sha256(demo),
        exp_name=args.exp_name, encoder_type='resnet-pretrained',
        task_config_path=str(task_path), dataset_manifest_sha256=sha256(demo.parent/'manifest.json'),
        intervention_handoff=args.handoff_to_keyboard,
        reset_distribution=args.reset_distribution,
        prefill_manifest=str(demo.parent/'manifest.json') if args.prefill_recovery_replay else None,
        prefill_manifest_sha256=sha256(demo.parent/'manifest.json') if args.prefill_recovery_replay else None,
        schema=dataset['schema'],task_config_sha256=sha256(task_path),reward_mode=args.reward_mode,
        intervention=args.intervention,seed=args.seed,reset_seed_base=args.reset_seed_base,
        actor_steps=args.actor_steps,learner_iterations=args.learner_iterations,
        start_actor_steps=start_steps,start_updates=start_updates,training_starts=args.training_starts,
        buffer_period=args.buffer_period,batch_size=args.batch_size,capacity=20000,cta_ratio=2,
        publish_period=50,trainer_port=ports[0],broadcast_port=ports[1],timeout=300,
        actor_period_s=(args.min_wall_seconds+90)/(args.actor_steps-start_steps) if args.min_wall_seconds else 0.,
        min_wall_seconds=args.min_wall_seconds,resume_commit=None,keyboard_test=args.keyboard_test,
        keyboard_mode=args.keyboard_mode,
        mouse_scene=args.mouse_scene, mouse_episode_steps=1200 if args.mouse_scene == 'offset' else 220,
        keyboard_test_lifecycle=args.keyboard_test_lifecycle)
    if parent:
        from serl_launcher.utils.sim_online import check_resume
        check_resume(config, parent)
        # Freeze parent metadata locally; append-only replay/checkpoints are referenced by hash.
        write_json(root/'parent_commit.json',parent)
        config['resume_commit']=str(root/'parent_commit.json')
        write_json(root/'commit.json',parent)
    write_json(root/'config.json',config)
    processes={};logs=[]
    env=dict(os.environ,MUJOCO_GL='egl',PYTHONDONTWRITEBYTECODE='1',JAX_PLATFORMS='cuda',
             XLA_PYTHON_CLIENT_PREALLOCATE='false',WANDB_MODE='disabled')
    library=str(Path(sys.executable).resolve().parents[1]/'lib')
    env['LD_LIBRARY_PATH']=library+(':'+env['LD_LIBRARY_PATH'] if env.get('LD_LIBRARY_PATH') else '')
    report=dict(status='failed',config=config,parent_run=str(args.resume_from.resolve()) if args.resume_from else None)
    started=time.monotonic()
    def launch(role):
        stream=(root/f'{role}.log').open('w');logs.append(stream)
        cmd=[sys.executable,'examples/train_rlpd.py',f'--exp_name={args.exp_name}',f'--{role}',
             '--debug',f'--checkpoint_path={root}',f'--sim_run_config={root/"config.json"}']
        role_env = dict(env)
        if role == 'actor' and args.intervention == 'keyboard':
            role_env['MUJOCO_GL'] = 'glfw'
        processes[role]=subprocess.Popen(cmd,cwd=ROOT,env=role_env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
    try:
        launch('learner')
        deadline=time.monotonic()+300
        while not (root/'learner_ready.json').exists():
            if processes['learner'].poll() is not None:
                raise RuntimeError('Learner startup failed; see learner.log')
            if time.monotonic()>deadline:
                raise TimeoutError('Learner startup timeout')
            time.sleep(.5)
        launch('actor')
        print(f'RUNNING {root}: actor target {args.actor_steps}, learner target {args.learner_iterations}',flush=True)
        deadline=time.monotonic()+args.session_timeout
        while any(proc.poll() is None for proc in processes.values()):
            if args.interrupt_after and (root/'actor_progress.json').exists():
                progress=json.loads((root/'actor_progress.json').read_text())
                if progress['steps']-start_steps>=args.interrupt_after:
                    os.killpg(processes['actor'].pid,signal.SIGKILL)
                    report.update(status='interrupted',intentional_fault='SIGKILL actor',
                                  observed_actor_steps=progress['steps'],
                                  last_committed_steps=json.loads((root/'commit.json').read_text())['actor_steps'])
                    break
            for role,proc in processes.items():
                if proc.poll() not in (None,0):
                    raise RuntimeError(f'{role} failed with {proc.returncode}; inspect its log')
            if time.monotonic()>deadline:
                raise TimeoutError('Joint run deadline')
            time.sleep(.5)
        if report['status']!='interrupted':
            actor=json.loads((root/'actor_summary.json').read_text())
            learner=json.loads((root/'learner_summary.json').read_text())
            assert actor['total_steps']==learner['acknowledged_transitions']
            if args.intervention != 'keyboard' or not actor.get('stopped_by_user'):
                assert actor['total_steps']==args.actor_steps
                assert learner['total_updates']==args.learner_iterations
                assert actor['received_networks']>=2 and learner['first_update_parameter_delta']>0
                assert actor['seconds']>=args.min_wall_seconds and learner['seconds']>=args.min_wall_seconds
                assert learner['update_coverage_seconds']>=args.min_wall_seconds
            assert learner['state_step']==learner['total_updates']*config['cta_ratio']
            report.update(status='passed',actor=actor,learner=learner)
            if args.intervention == 'keyboard':
                report['human_acceptance'] = 'pending independent event/replay audit'
                report['synthetic'] = args.keyboard_test
    except Exception as error:
        report['error']=repr(error)
        raise
    finally:
        for proc in processes.values():
            if proc.poll() is None:
                os.killpg(proc.pid,signal.SIGTERM)
                try:proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid,signal.SIGKILL);proc.wait()
        for stream in logs:stream.close()
        report.update(seconds=time.monotonic()-started,exit_codes={role:p.returncode for role,p in processes.items()})
        if (root/'commit.json').exists():
            report['commit_sha256']=sha256(root/'commit.json')
        write_json(root/'report.json',report)
        print(json.dumps({k:report[k] for k in ('status','seconds','exit_codes')}),flush=True)
    return 2 if report['status']=='interrupted' else 0


if __name__=='__main__':
    sys.exit(main())
