#!/usr/bin/env python3
"""Audit and publish reversible training intervals; skip failures and force recordings."""
import argparse
from collections import Counter
import fcntl
import json
from pathlib import Path

import numpy as np

from luoshi_env.critic_failure_data import load_rows
from luoshi_env.episodes import file_hash
from luoshi_env.idle_training_view import propose_edges, static_state
from luoshi_env.training_ranges import INTERVAL_SCHEMA, INTERVAL_FILENAME, load_ranges, apply_ranges
from usb_insertion.recording import atomic_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--buffers',type=Path,required=True)
    p.add_argument('--labels',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--execute',action='store_true')
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    with (args.buffers/'.writer.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        previous=load_ranges(args.buffers)
        atomic_json(args.output/'previous-training-ranges.json',previous)
        entries=dict(previous.get('episodes',{})); results=[]
        for marker in sorted((args.buffers/'commits').glob('*.json')):
            m=json.loads(marker.read_text());eid=marker.stem;run=Path(m['episode_path']).parent
            result=dict(episode=eid,steps=m['final']['steps']);results.append(result)
            if (run/'force_telemetry').exists() or (run/'force-telemetry-report.json').exists():
                result['skipped']='force_telemetry';continue
            if m['final']['outcome']!='success':
                result['skipped']='outcome_'+m['final']['outcome'];continue
            if json.loads((run/'report.json').read_text())['status']!='passed':
                result['skipped']='not_passed';continue
            session=json.loads((run/'episode/session.json').read_text())
            arms=session['contract']['arm_order']
            if len(arms)!=1:
                result['skipped']='not_single_arm';continue
            command_path=run/'robots'/arms[0]/'submitted.json'
            commands=json.loads(command_path.read_text())[:m['final']['steps']]
            if len(commands)!=m['final']['steps'] or any(c['sequence']!=i for i,c in enumerate(commands)):
                raise ValueError('Invalid submitted command sequence: '+eid)
            actions=np.asarray([c['action'] for c in commands]);times=np.asarray([c['sent_monotonic_ns'] for c in commands],dtype=np.int64)
            old=entries.get(eid,{});old_start=old.get('start_step',0);old_stop=old.get('stop_exclusive',len(commands))
            start,stop=propose_edges(actions,times,old_start)
            stop=min(stop,old_stop)
            labelpath=args.labels/(eid+'.json');label=None
            if labelpath.exists():
                candidate=json.loads(labelpath.read_text())
                if candidate.get('commit_sha256')==file_hash(marker):label=candidate
            positives=[r for r in (label or {}).get('ranges',[]) if r['label']=='inserted']
            if positives:
                start=min(start,max(old_start,min(r['start'] for r in positives)-20))
            if stop < old_stop:
                # Only remove a tail explicitly labelled inserted through the raw terminal.
                covering=[r for r in positives if r['end']>=len(commands)]
                if not covering:
                    result['tail_kept_reason']='no_current_human_label_covering_terminal';stop=old_stop
                else:
                    stop=max(stop,min(r['start'] for r in covering)+20)
                    stop=min(stop,len(commands))
            if start==old_start and stop==old_stop:
                result.update(start=start,stop=stop,newly_excluded_steps=0);continue
            _,rows=load_rows(args.buffers,eid,file_hash(marker),session['contract'])
            if not np.allclose(np.stack([r['actions'] for r in rows]),actions,rtol=0,atol=1e-7):
                raise ValueError('Command/replay mismatch: '+eid)
            if start>old_start and not static_state(rows[old_start:start]):
                start=old_start;result['leading_kept_reason']='feedback_not_stationary'
            if stop<old_stop and not static_state(rows[stop-1:old_stop]):
                stop=old_stop;result['tail_kept_reason']='feedback_not_stationary'
            if stop<=start:raise ValueError('Empty interval: '+eid)
            if start!=old_start or stop!=old_stop:
                entry=dict(old,commit_sha256=file_hash(marker),start_step=start,stop_exclusive=stop,
                           original_steps=len(rows),commands_sha256=file_hash(command_path),
                           rule='edge_idle_3s_keep_1s_20steps_feedback_checked')
                if stop<len(rows):
                    entry.update(terminal_projection='confirmed_inserted_static_tail',label_sha256=file_hash(labelpath))
                view=dict(schema=INTERVAL_SCHEMA,episodes={eid:entry})
                load_ranges(args.buffers,view)
                trimmed=apply_ranges(rows,view)
                if sum(bool(r['dones']) for r in trimmed)!=1 or float(trimmed[-1]['rewards'])!=1:
                    raise ValueError('Invalid projected terminal: '+eid)
                entries[eid]=entry
            result.update(start=start,stop=stop,newly_excluded_steps=start-old_start+old_stop-stop,
                          newly_excluded_seconds=float((times[start]-times[old_start]+times[old_stop-1]-times[stop-1])/1e9))
            del rows
        document=dict(schema=INTERVAL_SCHEMA,rule='only successful, no force; static edges >=3s; keep >=1s/20steps; tail requires human success label',episodes=entries)
        load_ranges(args.buffers,document)
        report=dict(applied=args.execute,results=results,counts=dict(Counter(r.get('skipped','eligible') for r in results)),
                    changed_episodes=sum(r.get('newly_excluded_steps',0)>0 for r in results),
                    newly_excluded_steps=sum(r.get('newly_excluded_steps',0) for r in results),
                    newly_excluded_seconds=sum(r.get('newly_excluded_seconds',0) for r in results),
                    source_unchanged=True,view=document)
        atomic_json(args.output/'report.json',report)
        if args.execute:atomic_json(args.buffers/INTERVAL_FILENAME,document)
        print(json.dumps({k:v for k,v in report.items() if k not in ('results','view')},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
