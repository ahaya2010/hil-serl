#!/usr/bin/env python3
"""Freeze the development-selected policy, then run fresh complete-cycle tests."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
    os.environ.setdefault('MUJOCO_GL', 'egl')
    os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
    stages = ['bc-initial', 'bc-corrected-1', 'bc-corrected-2', 'bc-goal', 'bc-precision']
    reports = {stage: json.loads((root/stage/'report.json').read_text()) for stage in stages}
    # The 4000-series episodes are development comparisons. Neither fresh seed
    # set below participates in choosing the stage or in further training.
    stage = max(stages, key=lambda s: (reports[s]['evaluation']['successes'],
        -min(m['normalized_action_mse'] for m in reports[s]['metrics'])))
    checkpoint = Path(reports[stage]['best_checkpoint'])
    selection = dict(stage=stage, checkpoint=str(checkpoint),
        checkpoint_sha256=hashlib.sha256((checkpoint/'state.msgpack').read_bytes()).hexdigest(),
        criterion='Maximum complete-cycle success on shared development seeds 4000:4019; tie break validation action MSE',
        candidates={s: reports[s]['evaluation']['successes'] for s in stages},
        independent_seeds=list(range(10000,10040)), challenge_seeds=list(range(12000,12020)))
    with (root/'selection.json').open('x') as file:
        json.dump(selection, file, indent=2)
    def run(script, arguments, log):
        with (root/log).open('w') as file:
            subprocess.run(['bash', 'scripts/luoshi_python.sh', script, *map(str, arguments)],
                           stdout=file, stderr=subprocess.STDOUT, check=True)
    for name, seed, count, spread in [('final-selected-independent',10000,40,1),
                                       ('final-selected-challenge',12000,20,1.25)]:
        run('scripts/luoshi_mujoco.py', ['evaluate','--task','left_cycle','--checkpoint',checkpoint,
            '--output',root/name,'--seed',seed,'--episodes',count,'--spread',spread], name+'.log')
    report = json.loads((root/'final-selected-independent/report.json').read_text())
    for success, filename in [(True,'trained-autonomous-success'),(False,'trained-autonomous-failure')]:
        matches = [e for e in report['episodes'] if e['success'] == success]
        if matches:
            run('scripts/replay_luoshi_mujoco.py', ['--replay',root/'final-selected-independent',
                '--episode',f"eval-{matches[0]['seed']}",'--output',root/'videos'/(filename+'.mp4')], filename+'.log')
    run('scripts/report_luoshi_cycle.py', ['--root',root], 'report-final.log')
    print(json.dumps(selection, indent=2))


if __name__ == '__main__':
    main()
