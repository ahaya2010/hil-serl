#!/usr/bin/env python3
"""Synthetic end-to-end acceptance: collection/export + optional actual JAX training.

Never opens robot, camera, gripper or HID devices. GPU mode uses original BC and
SAC actor/learner scripts, not fake agents. Outputs are explicitly synthetic.
"""

import argparse
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--training', action='store_true')
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    config = json.loads((ROOT/'configs/hil_preheld/synthetic.json').read_text())
    config['output_dir'] = str(output/'online-episodes')
    config_path = output/'synthetic.json'
    config_path.write_text(json.dumps(config, indent=2)+'\n')
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', XLA_PYTHON_CLIENT_PREALLOCATE='false',
        PYTHONPATH=os.pathsep.join([str(ROOT/'serl_robot_infra'), str(ROOT/'serl_launcher'), str(ROOT/'examples')]))
    entry = [sys.executable, str(ROOT/'scripts/hil_preheld.py')]

    def run(name, arguments, timeout=600):
        with (output/(name+'.log')).open('x') as log:
            subprocess.run([*entry, *arguments], env=env, cwd=ROOT, stdout=log,
                           stderr=subprocess.STDOUT, check=True, timeout=timeout)

    run('collect', ['collect','--config',str(config_path),'--scripted','--episodes','4','--output',str(output/'demos')])
    run('export', ['export','--episodes-dir',str(output/'demos'),'--output',str(output/'dataset'),
        '--validation-episodes','1','--test-episodes','1','--allow-synthetic'])
    report = dict(synthetic=True, hardware_opened=False, collection_export_passed=True,
                  training_requested=args.training)
    if args.training:
        common = ['--config',str(config_path),'--dataset',str(output/'dataset')]
        run('bc', ['bc',*common,'--run-dir',str(output/'bc'),'--steps','2'])
        processes = []
        logs = []
        try:
            # Process-specific ports reduce clashes with development learners.
            port = 16000 + os.getpid()%10000
            network = ['--trainer-port',str(port),'--broadcast-port',str(port+1)]
            for role, count in [('learner',3),('actor',24)]:
                log = (output/(role+'.log')).open('x')
                logs.append(log)
                command = [*entry,role,*common,'--run-dir',str(output/'rl'), '--steps',str(count),*network]
                if role=='actor':
                    command += ['--scripted']
                processes.append(subprocess.Popen(command, env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT))
                if role=='learner':
                    # Avoid racing the launcher run identity file; no readiness assumption.
                    deadline = time.monotonic()+15
                    while not (output/'rl/hil_contract.json').exists():
                        if processes[0].poll() is not None or time.monotonic()>deadline:
                            raise RuntimeError('Learner launcher failed; inspect learner.log')
                        time.sleep(.05)
            deadline = time.monotonic()+600
            while any(p.poll() is None for p in processes):
                if any(p.poll() not in (None,0) for p in processes):
                    raise RuntimeError('Actor/learner failed; inspect logs')
                if time.monotonic()>deadline:
                    raise TimeoutError('Actor/learner did not complete')
                time.sleep(.5)
            if any(p.returncode for p in processes):
                raise RuntimeError('Actor/learner did not exit cleanly')
        finally:
            for process in processes:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
            for log in logs:
                log.close()
        def rows(folder):
            result = []
            for path in sorted((output/'rl'/folder).glob('*.pkl')):
                with path.open('rb') as stream:
                    result.extend(pickle.load(stream))
            return result
        online, demo = rows('buffer'), rows('demo_buffer')
        if len(online)!=24 or len(demo)!=9 or sum(t['rewards'] for t in online)!=3:
            raise AssertionError(f'Incorrect buffer routing: online={len(online)}, demo={len(demo)}')
        if not all(t['dones'] for t in demo) or not any(t['masks']==1 for t in demo):
            raise AssertionError('Isolated correction frame/mask handling changed')
        actor_report = json.loads((output/'rl/actor_summary.json').read_text())
        if actor_report['received_networks'] < 1 or not any(t['infos']['policy_version'] > 0 for t in online):
            raise AssertionError('Actor did not apply received learner parameters between episodes')
        report.update(bc_updates=2, sac_updates=3, online_transitions=len(online),
                      correction_transitions=len(demo), actor_learner_passed=True,
                      applied_policy_updates=actor_report['received_networks'])
    (output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__=='__main__':
    main()
