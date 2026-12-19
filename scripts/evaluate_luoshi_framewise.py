#!/usr/bin/env python3
"""Read-only full validation curves for a frozen critic experiment."""
import argparse
import json
import os
from pathlib import Path
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')

from luoshi_env.critic_failure_data import load_rows, prepare_rows
from luoshi_env.episodes import file_hash
from luoshi_env.framewise_evaluation import evaluate_frames,save_framewise
from luoshi_env.policies import create_agent
from serl_launcher.utils.offline_training import restore_snapshot


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--buffers',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--large-action',type=float,nargs=6,default=[0,0,-1,0,0,0])
    args=p.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    meta=json.loads((args.checkpoint/'metadata.json').read_text())
    split=json.loads((args.source/'split.json').read_text())
    audit=json.loads((args.source/'data-audit.json').read_text())
    rows=[]
    for e in audit:
        if e['group']!='demo_validation':continue
        if e['episode'] not in split['groups']['demo_validation']:raise ValueError('Split mismatch')
        _,raw=load_rows(args.buffers,e['episode'],split['commit_sha256'][e['episode']],meta['contract'])
        part=prepare_rows(raw,e['prefix'],split['training_ranges'],expert=True)
        if len(part)!=e['rows']:raise ValueError('Frozen validation changed')
        rows.extend(part)
    if {r['infos']['episode_id'] for r in rows}!=set(split['groups']['demo_validation']):raise ValueError('Missing validation episodes')
    model=create_agent(meta['contract'],meta['model'])
    state,_=restore_snapshot(args.checkpoint,model.state);model=model.replace(state=state)
    values=evaluate_frames(model,rows,args.large_action)
    report=save_framewise(args.output,rows,values,dict(checkpoint=str(args.checkpoint.resolve()),
        checkpoint_sha256=file_hash(args.checkpoint/'state.msgpack'),source=str(args.source.resolve()),
        split_sha256=file_hash(args.source/'split.json'),large_action=args.large_action,
        policy='Actor contained in this checkpoint; BC5500 when critic-only training froze actor',
        hardware_used=False))
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
