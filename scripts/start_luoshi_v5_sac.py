#!/usr/bin/env python3
"""Start/reuse the configured online Learner; never connect to robot hardware."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'serl_robot_infra'))
from usb_insertion.recording import atomic_json


def load_profile(path):
    profile = json.loads(Path(path).read_text())
    for key in ('bc_checkpoint','critic_checkpoint','reward_acceptance','demo_prefixes','output'):
        profile[key] = str((ROOT/profile[key]).resolve())
    return profile


def command(profile, buffers):
    base = Path(profile['output'])
    inputs = base/'inputs'
    cmd = [sys.executable,'-B',str(ROOT/'scripts/luoshi_train_sac.py'),
        '--bc-checkpoint',profile['bc_checkpoint'],'--critic-checkpoint',profile['critic_checkpoint'],
        '--buffers',str(buffers),'--audit',str(inputs/'audit.json'),
        '--insertion-manifest',str(inputs/'prefixes.json'),'--data-snapshot',str(inputs/'partitions.json'),
        '--output',str(base/'training'),'--serve','--watch-replay','--online-utd','0','--warmup','0']
    for key in ('actor_lr','critic_lr','temperature_lr','target_entropy','temperature_init','updates',
                'batch_size','cta_ratio','discount','publish_period','online_block_steps','online_block_episodes'):
        cmd.extend(['--'+key.replace('_','-'),str(profile[key])])
    for key in ('fixed_std', 'fixed_temperature', 'bc_actor_weight', 'bc_source'):
        if key in profile:
            cmd.extend(['--'+key.replace('_','-'), str(profile[key])])
    return cmd


def process_alive(record):
    try:
        stat=Path(f'/proc/{record["pid"]}/stat').read_text().split(') ',1)[1].split()
        return stat[0] != 'Z' and stat[19] == record['start_ticks']
    except (FileNotFoundError, ProcessLookupError):
        return False


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--profile',type=Path,default=ROOT/'configs/luoshi_session/v5-online-sac.json')
    p.add_argument('--buffers',type=Path,required=True)
    p.add_argument('--prepare-only',action='store_true')
    p.add_argument('--worker',action='store_true')
    args=p.parse_args();profile=load_profile(args.profile);base=Path(profile['output'])
    base.mkdir(parents=True,exist_ok=True)
    if args.worker or args.prepare_only:
        prepared=base/'inputs/ready.json'
        if not prepared.exists():
            from luoshi_env.online_sac_inputs import prepare_inputs
            prepare_inputs(profile,args.buffers,base/'inputs')
        elif json.loads(prepared.read_text())['profile'] != profile:
            raise ValueError('Prepared input profile differs; use a new output directory')
        if args.prepare_only:return
        cmd=command(profile,args.buffers)
        atomic_json(base/'launch-command.json',dict(command=cmd,profile=profile))
        os.execv(sys.executable,cmd)
    with (base/'launch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        path=base/'launcher.json'
        record=json.loads(path.read_text()) if path.exists() else None
        if record and process_alive(record):
            if record['profile'] != profile or record['buffers'] != str(args.buffers.resolve()):
                raise ValueError('Active Learner configuration differs')
        else:
            if (base/'training').exists():
                raise RuntimeError('Previous Learner stopped; choose explicit resume/new run, not an automatic restart')
            with (base/'learner.log').open('ab') as stream:
                child=subprocess.Popen([sys.executable,'-B',str(Path(__file__).resolve()),
                    '--profile',str(args.profile.resolve()),'--buffers',str(args.buffers.resolve()),'--worker'],
                    cwd=ROOT,stdin=subprocess.DEVNULL,stdout=stream,stderr=stream,start_new_session=True)
            ticks=Path(f'/proc/{child.pid}/stat').read_text().split(') ',1)[1].split()[19]
            record=dict(pid=child.pid,start_ticks=ticks,profile=profile,buffers=str(args.buffers.resolve()))
            atomic_json(path,record)
        print('等待在线Learner准备；日志：'+str(base/'learner.log'),file=sys.stderr,flush=True)
        started=time.monotonic()
        while not (base/'training/ready.json').exists():
            if not process_alive(record):
                raise RuntimeError('Learner failed; inspect '+str(base/'learner.log'))
            if time.monotonic()-started>1800:
                raise TimeoutError('Learner preparation exceeded 30 minutes; inspect log before retry')
            time.sleep(1)
        if not process_alive(record):
            raise RuntimeError('Learner exited; cannot use stale ready.json')
        print(base/'training',flush=True)


if __name__=='__main__':
    main()
