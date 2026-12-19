#!/usr/bin/env python3
"""Finish the in-progress audit, then run one offline SAC pilot with visible status."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'serl_robot_infra'))
from usb_insertion.recording import atomic_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--audit',type=Path,required=True)
    p.add_argument('--audit-pid',type=int,required=True)
    p.add_argument('--preflight',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--buffers',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--status',type=Path,required=True)
    a=p.parse_args();a.status.parent.mkdir(parents=True,exist_ok=True)
    if a.status.exists() and json.loads(a.status.read_text()).get('status')=='waiting_for_visual_reward':
        raise RuntimeError('User selected visual reward first. This manual-reward queue must not restart.')
    with a.status.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            began=time.monotonic()
            while True:
                audit=json.loads(a.audit.read_text())
                if audit.get('status')=='completed':break
                if time.monotonic()-began>6*3600:raise TimeoutError('Audit exceeded six hours')
                os.kill(a.audit_pid,0)
                command=Path(f'/proc/{a.audit_pid}/cmdline').read_bytes()
                if b'luoshi_audit_online.py' not in command:raise RuntimeError('Audit worker disappeared')
                atomic_json(a.status,dict(status='waiting_for_audit',audit_completed=audit['completed'],
                    audit_total=audit['total'],training_started=False,pid=os.getpid()))
                time.sleep(15)
            if json.loads(a.preflight.read_text()).get('status')!='passed':
                raise RuntimeError('SAC preflight must pass')
            atomic_json(a.status,dict(status='training',training_started=True,pid=os.getpid(),output=str(a.output)))
            log=a.status.parent/'sac-training.log'
            cmd=[str(ROOT/'scripts/luoshi_python.sh'),'-B',str(ROOT/'scripts/luoshi_train_sac.py'),
                '--bc-checkpoint',str(a.checkpoint),'--audit',str(a.audit),'--buffers',str(a.buffers),
                '--output',str(a.output),'--warmup','500','--updates','1500','--batch-size','16']
            with log.open('x') as stream:
                subprocess.run(['bash',*cmd],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=True)
            report=json.loads((a.output/'report.json').read_text())
            atomic_json(a.status,dict(status='passed',training_started=True,training=report,
                audit_completed=audit['completed'],audit_total=audit['total'],eligible=audit['eligible'],
                eligible_outcomes=audit['eligible_outcomes']))
            doc=ROOT/'docs/11-06-online数据核验与SAC及视觉奖励训练.md'
            if doc.exists():
                with doc.open('a') as stream:
                    stream.write('\n## 后台任务最终结果\n\n核验完成 '+str(audit['completed'])+' 条，合格 '+str(audit['eligible'])+
                        ' 条；分布：'+json.dumps(audit['eligible_outcomes'],ensure_ascii=False)+
                        '。首轮离线 SAC 训练与 checkpoint 回读通过，累计 '+str(report['steps'])+
                        ' 个优化步骤（500 critic-only + 1500 联合更新）。最新候选：`'+report['checkpoint']+
                        '`。尚无实机自主成功率评估，视觉奖励未启用。完整指标见实验目录 report.json。\n')
        except BaseException as exc:
            atomic_json(a.status,dict(status='failed',error=repr(exc),output=str(a.output)))
            raise

if __name__=='__main__':main()
