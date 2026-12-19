#!/usr/bin/env python3
"""Aggregate real deployment trials or time a manual post-failure recovery. No robot IO."""
import argparse
import csv
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'serl_robot_infra'))
from luoshi_env.trial_metrics import summarize
from usb_insertion.recording import atomic_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('summarize')
    p.add_argument('--root', type=Path, required=True, help='Directory containing trial run directories')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, help='Only summarize this policy version within a shared data root')
    p = sub.add_parser('recovery')
    p.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'recovery':
        trial = json.loads((args.run/'trial-metrics.json').read_text())
        if not trial['started'] or trial['success']:
            raise ValueError('Recovery timing requires a started failed/unfinished trial')
        target = args.run/'failure-recovery.json'
        # Reserve once, preventing accidental overwrite and concurrent timers.
        with target.open('x') as f:
            json.dump(dict(status='waiting', duration_s=None), f)
        print('仅计时，不连接机器人。请通过既有控制入口复位。')
        try:
            input('准备开始复位时按 Enter：')
            start = time.monotonic_ns()
            atomic_json(target, dict(status='started', start_monotonic_ns=start, duration_s=None))
            input('恢复至下一条初始位置、准备就绪后按 Enter：')
            end = time.monotonic_ns()
            atomic_json(target, dict(status='completed', start_monotonic_ns=start,
                                     end_monotonic_ns=end, duration_s=(end-start)/1e9))
        except (KeyboardInterrupt, EOFError):
            atomic_json(target, dict(status='cancelled', duration_s=None))
            return 1
        print(target)
        return 0
    if not args.root.is_dir():
        raise ValueError('Trial root does not exist')
    version = (json.loads((args.checkpoint/'metadata.json').read_text())['state_sha256']
               if args.checkpoint else None)
    trials, pending, groups, seen, episode_ids = [], [], set(), set(), set()
    for path in sorted(args.root.rglob('session.json')):
        # Only the root session, not episode/session.json.
        if path.parent.name == 'episode':
            continue
        session = json.loads(path.read_text())
        if not session.get('evaluation_enabled'):
            continue
        if version is not None and session.get('policy', {}).get('version') != version:
            continue
        run = path.parent.resolve()
        if run in seen:
            continue
        seen.add(run)
        metric = run/'trial-metrics.json'
        if not metric.exists():
            pending.append(str(run))
            continue
        trial = json.loads(metric.read_text())
        report = json.loads((run/'report.json').read_text())
        if any(trial[k] != report[k] for k in ('status', 'outcome')):
            raise ValueError('Trial metrics differ from final report: '+str(run))
        if trial['episode_id'] in episode_ids:
            raise ValueError('Duplicate episode ID: '+trial['episode_id'])
        episode_ids.add(trial['episode_id'])
        if any(trial[k] != session[k] for k in ('episode_id', 'backend', 'contract_sha256', 'policy')):
            raise ValueError('Trial identity differs from session: '+str(run))
        groups.add((trial['backend'], trial['contract_sha256'], trial['policy'].get('version'),
                    trial['policy'].get('sampling')))
        recovery = run/'failure-recovery.json'
        if recovery.exists():
            r = json.loads(recovery.read_text())
            if r.get('status') == 'completed':
                trial['failure_recovery_s'] = r['duration_s']
        trial['run'] = str(run)
        trials.append(trial)
    if len(groups) > 1:
        raise ValueError('Mixed checkpoints, sampling, environments or live/synthetic data; summarize each separately')
    if not trials and not pending:
        raise ValueError('No evaluation-enabled sessions found')
    report = summarize(trials)
    report.update(root=str(args.root.resolve()), pending_or_incomplete_runs=pending,
                  results_complete=not pending, group=[list(g) for g in groups], trials=trials,
                  checkpoint_version_filter=version)
    args.output.mkdir(parents=True, exist_ok=False)
    atomic_json(args.output/'summary.json', report)
    fields = ['episode_id', 'status', 'outcome', 'started', 'success', 'autonomous_success',
              'assisted', 'human_steps', 'hold_steps', 'attempt_duration_s', 'cycle_time_s',
              'alignment_s', 'contact_s', 'insertion_s', 'failure_recovery_s', 'run']
    with (args.output/'trials.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for trial in trials:
            row = {k: trial.get(k) for k in fields}
            row.update({k+'_s': v for k, v in trial['phase_seconds'].items()})
            writer.writerow(row)
    import html
    # The full JSON is escaped; table episode IDs originate in run directory names.
    html_rows = ''.join('<tr>'+''.join('<td>'+html.escape(str(t.get(k, '')))+'</td>' for k in
                       ('episode_id','outcome','autonomous_success','assisted','cycle_time_s'))+'</tr>' for t in trials)
    (args.output/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>部署评测</title>'
        '<h1>部署评测</h1><p>自主成功率：'+str(report['autonomous_success_rate_percent'])+'%；含人工完成成功率：'
        +str(report['success_rate_percent'])+'%。未完成记录：'+str(len(pending))+'</p>'
        '<table border="1"><tr><th>回合</th><th>结果</th><th>自主成功</th><th>人工干预</th><th>成功完成秒数</th></tr>'
        +html_rows+'</table><pre>'+html.escape(json.dumps({k:v for k,v in report.items() if k!='trials'},indent=2,ensure_ascii=False))+'</pre>')
    print(json.dumps({k:v for k,v in report.items() if k not in ('trials','group')},indent=2,ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
