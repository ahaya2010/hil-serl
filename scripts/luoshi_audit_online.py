#!/usr/bin/env python3
"""Read-only, resumable online audit; full verify without duplicate replay videos."""
import argparse
from collections import Counter
import contextlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
for package in ('serl_robot_infra', 'serl_launcher'):
    sys.path.insert(0, str(ROOT/package))
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
from usb_insertion.recording import atomic_json, read_steps
from luoshi_env.episodes import file_hash


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--buffers', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    inventory = []
    for run in sorted(args.root.glob('online*')):
        if not (run/'report.json').is_file():
            continue
        report = json.loads((run/'report.json').read_text())
        if report.get('mode') != 'online':
            continue
        inventory.append(dict(run=str(run.absolute()), status=report['status'],
            outcome=report['outcome'], steps=report['steps'], error=report.get('error')))
    atomic_json(args.output/'inventory.json', inventory)
    results = []
    for entry in inventory:
        run = Path(entry['run'])
        result_path = args.output/(run.name+'.json')
        if result_path.exists():
            result = json.loads(result_path.read_text())
            if (result.get('source_report_sha256') != file_hash(run/'report.json')
                    or (result.get('eligible') and file_hash(args.buffers/'commits'/(result['episode_id']+'.json')) != result['commit_sha256'])):
                raise ValueError('Source changed since audit: '+str(run))
        else:
            result = dict(entry, source_report_sha256=file_hash(run/'report.json'), eligible=False)
            if entry['status'] != 'passed' or entry['outcome'] not in ('success', 'failure'):
                result['exclusion'] = 'not_completed_and_labelled'
            else:
                try:
                    import cv2
                    import numpy as np
                    from luoshi_env.verification import verify
                    destination = args.output/run.name
                    if destination.exists():
                        destination = args.output/(run.name+'-retry-'+str(time.time_ns()))
                    with (args.output/(run.name+'.log')).open('w') as log, contextlib.redirect_stdout(log):
                        verify(run, args.buffers, destination, video=False)
                    check = json.loads((destination/'report.json').read_text())
                    result.update(eligible=True, verification=check)
                    session = json.loads((run/'episode/session.json').read_text())
                    marker = args.buffers/'commits'/(session['episode_id']+'.json')
                    result.update(episode_id=session['episode_id'], commit_sha256=file_hash(marker),
                                  contract_sha256=session['contract_sha256'])
                    result['outcome'] = json.loads(marker.read_text())['final']['outcome']
                    counts = Counter(); takeovers = set(); quality = {}; frames = []
                    chosen = set(np.linspace(0,entry['steps']-1,6,dtype=int))
                    for arrays, meta in read_steps(run/'episode'):
                        command = meta['command']; counts[command['source']] += 1
                        if command['source']=='human' and command['takeover_id']>0:
                            takeovers.add(command['takeover_id'])
                        if command['sequence'] not in chosen:
                            continue
                        images = []
                        for key in session['contract']['images']:
                            rgb = arrays['obs_'+key][0]; gray = cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
                            quality.setdefault(key,[]).append(dict(mean=float(gray.mean()),
                                dark_fraction=float((gray<8).mean()),bright_fraction=float((gray>247).mean()),
                                laplacian_variance=float(cv2.Laplacian(gray,cv2.CV_64F).var())))
                            images.append(cv2.resize(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),(256,256)))
                        tile = np.concatenate(images,axis=1)
                        cv2.putText(tile,str(command['sequence'])+' '+command['source'],(8,22),
                                    cv2.FONT_HERSHEY_SIMPLEX,.6,(0,255,0),1)
                        frames.append(tile)
                    cv2.imwrite(str(destination/'contact.jpg'),np.concatenate(frames,axis=0))
                    result.update(control_sources=dict(counts),takeover_segments=len(takeovers),
                                  image_quality_samples=quality)
                except Exception as exc:
                    result.update(eligible=False,exclusion='verification_failed',error=repr(exc))
            atomic_json(result_path,result)
        results.append(result)
        atomic_json(args.output/'summary.json',dict(status='running',completed=len(results),total=len(inventory),
            eligible=sum(r['eligible'] for r in results),
            outcomes=dict(Counter(r['outcome'] for r in results)),results=results))
        print(json.dumps(dict(completed=len(results),total=len(inventory),run=run.name,
                              eligible=result['eligible'],error=result.get('error')),ensure_ascii=False),flush=True)
    summary=json.loads((args.output/'summary.json').read_text())
    summary.update(status='completed',eligible_outcomes=dict(Counter(r['outcome'] for r in results if r['eligible'])),
                   hardware_connected=False,finished_at=time.time())
    atomic_json(args.output/'summary.json',summary)

if __name__=='__main__':
    main()
