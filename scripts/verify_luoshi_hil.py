#!/usr/bin/env python3
"""No-device AR-5 dual pipeline acceptance, with optional real BC/SAC updates.

Synthetic images, motion and operator labels test the software data path only.
No AR SDK, camera, gripper or mouse is opened. Never use these success counts as
physical task performance. Every run uses a fresh output directory.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / name) for name in ('serl_robot_infra', 'serl_launcher', 'examples')]


def audit_raw_journals(directory, rows):
    """Cross-check archived training transitions against validated raw episodes."""
    import numpy as np
    from luoshi_env.data import episode_transitions

    episodes = {}
    provenance = ('schema', 'episode_id', 'step', 'action_source', 'arm_sources',
                  'control_epoch', 'takeover_id', 'contract_sha256', 'source_domain',
                  'policy_version', 'succeed')
    for row in rows:
        episode_id, step = row['infos']['episode_id'], row['infos']['step']
        if episode_id not in episodes:
            path = Path(directory) / episode_id
            if path.parent != Path(directory):
                raise AssertionError('Unsafe raw journal episode ID')
            _, _, episodes[episode_id] = episode_transitions(path, allow_synthetic=True)
        raw = episodes[episode_id][step]
        if (any(row['infos'][key] != raw['infos'][key] for key in provenance)
                or any(row[key] != raw[key] for key in ('rewards', 'masks', 'dones'))
                or not np.array_equal(row['actions'], raw['actions'])
                or any(not np.array_equal(row[k][name], raw[k][name])
                       for k in ('observations', 'next_observations') for name in raw[k])):
            raise AssertionError(f'Raw journal differs from replay: {episode_id}/{step}')
    return dict(status='passed', episodes=len(episodes), transitions=len(rows),
                compared='provenance, executed actions, observations, next observations, rewards, masks, dones')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--training', action='store_true')
    parser.add_argument('--layout', choices=['dual_preheld', 'table_fixed_left'], default='dual_preheld')
    parser.add_argument('--resume', action='store_true', help='Also verify BC continuation and SAC paired-buffer continuation')
    args = parser.parse_args()
    if args.resume and not args.training:
        parser.error('--resume requires --training')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    config = json.loads((ROOT / 'configs/luoshi_dual_hil/synthetic.json').read_text())
    config['output_dir'] = str(output / 'online-episodes')
    if args.layout == 'table_fixed_left':
        config.update(task_layout=args.layout, table_top_z_m=.72,
                      task_version='luoshi-table_fixed_left-insert-v1')
    config_path = output / 'synthetic.json'
    config_path.write_text(json.dumps(config, indent=2) + '\n')
    project_paths = [str(ROOT / name) for name in ('serl_robot_infra', 'serl_launcher', 'examples')]
    if os.environ.get('PYTHONPATH'):
        project_paths.append(os.environ['PYTHONPATH'])
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', XLA_PYTHON_CLIENT_PREALLOCATE='false',
        PYTHONPATH=os.pathsep.join(project_paths))
    for name in ('LUOSHI_HIL_EXECUTE', 'LUOSHI_HIL_SCRIPTED'):
        environment.pop(name, None)
    entry = [sys.executable, str(ROOT / 'scripts/luoshi_hil.py')]

    def run(name, arguments, timeout=600):
        with (output / (name + '.log')).open('x') as log:
            subprocess.run([*entry, *arguments], env=environment, cwd=ROOT, stdout=log,
                           stderr=subprocess.STDOUT, check=True, timeout=timeout)

    run('check', ['check', '--config', str(config_path)])
    run('collect', ['collect', '--config', str(config_path), '--scripted', '--episodes', '4',
                    '--output', str(output / 'demos')])
    run('export', ['export', '--episodes-dir', str(output / 'demos'), '--output', str(output / 'dataset'),
                  '--validation-episodes', '1', '--test-episodes', '1', '--allow-synthetic'])
    from luoshi_env.data import episode_transitions
    demos = sorted((output / 'demos').glob('*/session.json'))
    if len(demos) != 4:
        raise AssertionError('Expected four synthetic episodes')
    for path in demos:
        _, final, rows = episode_transitions(path.parent, allow_synthetic=True)
        if final['outcome'] != 'success' or len(rows) != 8:
            raise AssertionError('Synthetic collect scenario should have eight labelled transitions')
        if not all(row['actions'].shape == (12,) and row['observations']['state'].shape == (1, 105) for row in rows):
            raise AssertionError('Dual-arm action/state dimensions changed')
    report = dict(synthetic=True, hardware_opened=False, scope='dual-arm software plumbing, not physical success',
                  collection_export_passed=True, collection_episodes=4, training_requested=args.training,
                  task_layout=args.layout)
    if args.training:
        from luoshi_env.replay import read_committed, audit_buffers
        common = ['--config', str(config_path), '--dataset', str(output / 'dataset')]
        run('bc', ['bc', *common, '--run-dir', str(output / 'bc'), '--steps', '2'])
        bc_report = json.loads((output / 'bc/report.json').read_text())
        if bc_report['final_update'] != 2 or not bc_report['restored_next_update_exact']:
            raise AssertionError('BC snapshot restoration failed')

        def online_round(label, learner_steps, actor_steps):
            processes, logs = [], []
            try:
                port = 16000 + os.getpid() % 10000
                network = ['--trainer-port', str(port), '--broadcast-port', str(port + 1)]
                for role, count in [('learner', learner_steps), ('actor', actor_steps)]:
                    log = (output / (label + '-' + role + '.log')).open('x')
                    logs.append(log)
                    command = [*entry, role, *common, '--run-dir', str(output / 'rl'), '--steps', str(count), *network]
                    if role == 'actor':
                        command.append('--scripted')
                    processes.append(subprocess.Popen(command, env=environment, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT))
                    if role == 'learner':
                        deadline = time.monotonic() + 20
                        while not (output / 'rl/hil_contract.json').exists():
                            if processes[0].poll() is not None or time.monotonic() > deadline:
                                raise RuntimeError('Learner launcher failed; inspect log')
                            time.sleep(.05)
                deadline = time.monotonic() + 600
                while any(process.poll() is None for process in processes):
                    if any(process.poll() not in (None, 0) for process in processes):
                        raise RuntimeError('Actor/learner failed; inspect logs')
                    if time.monotonic() > deadline:
                        raise TimeoutError('Actor/learner did not complete')
                    time.sleep(.5)
                if any(process.returncode for process in processes):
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

        online_round('initial', 3, 24)
        online = read_committed(output / 'rl', 'buffer')
        corrections = read_committed(output / 'rl', 'demo_buffer')
        if len(online) != 24 or len(corrections) != 9 or sum(row['rewards'] for row in online) != 3:
            raise AssertionError(f'Incorrect routing: online={len(online)}, corrections={len(corrections)}')
        if not all(row['dones'] for row in corrections) or not any(row['masks'] == 1 for row in corrections):
            raise AssertionError('Isolated correction frame/mask handling changed')
        actor_report = json.loads((output / 'rl/actor_summary.json').read_text())
        learner_report = json.loads((output / 'rl/learner_summary.json').read_text())
        if (actor_report['online_last_id'] != 23 or actor_report['intervention_last_id'] != 8
                or learner_report['last_update_ids'] != {'actor_env': 23, 'actor_env_intvn': 8}):
            raise AssertionError('Online/correction transport cursors must count their own transitions')
        if actor_report['received_networks'] < 1 or not any(row['infos']['policy_version'] > 0 for row in online):
            raise AssertionError('No new learner parameters were applied')
        for row in online:
            if row['actions'].shape != (12,) or not all(key in row['infos'] for key in ('episode_id', 'step', 'arm_sources', 'takeover_id')):
                raise AssertionError('Online buffers lost dual-arm provenance')
        report.update(bc_updates=2, sac_updates=3, online_transitions=len(online),
                      correction_transitions=len(corrections), actor_learner_passed=True,
                      raw_journal_audit=audit_raw_journals(output / 'online-episodes', online),
                      applied_policy_updates=actor_report['received_networks'], buffer_audit=audit_buffers(output / 'rl'))
        run('evaluate-bc', ['evaluate', *common, '--checkpoint', bc_report['final_checkpoint'],
                           '--output', str(output / 'eval-bc'), '--episodes', '1', '--scripted'])
        run('evaluate-sac', ['evaluate', *common, '--checkpoint', str(output / 'rl'), '--checkpoint-step', '2',
                            '--output', str(output / 'eval-sac'), '--episodes', '1', '--scripted'])
        for name in ('eval-bc', 'eval-sac'):
            evaluation = json.loads((output / name / 'evaluation.json').read_text())
            if evaluation['attempts'] != 1 or evaluation['autonomous_successes'] != 0 or evaluation['assisted_successes'] != 1:
                raise AssertionError('Evaluation incorrectly counted intervention success as autonomous')
        if len(read_committed(output / 'rl', 'buffer')) != 24:
            raise AssertionError('Evaluation contaminated the training buffer')
        report['checkpoint_evaluation_passed'] = True
        if args.resume:
            run('bc-resume', ['bc', *common, '--run-dir', str(output / 'bc-resumed'), '--steps', '3',
                              '--resume-from', bc_report['final_checkpoint']])
            resumed = json.loads((output / 'bc-resumed/report.json').read_text())
            if resumed['start_update'] != 2 or resumed['updates_this_run'] != 1:
                raise AssertionError('BC did not continue from saved optimizer state')
            online_round('resumed', 5, 32)
            resumed_online = read_committed(output / 'rl', 'buffer')
            resumed_corrections = read_committed(output / 'rl', 'demo_buffer')
            if len(resumed_online) != 32 or len(resumed_corrections) != 12:
                raise AssertionError('SAC continuation duplicated or lost paired buffers')
            actor_report = json.loads((output / 'rl/actor_summary.json').read_text())
            learner_report = json.loads((output / 'rl/learner_summary.json').read_text())
            if (actor_report['online_last_id'] != 31 or actor_report['intervention_last_id'] != 11
                    or learner_report['last_update_ids'] != {'actor_env': 31, 'actor_env_intvn': 11}):
                raise AssertionError('Resumed actor/learner transport cursor mismatch')
            report.update(resume_passed=True, resumed_online_transitions=32, resumed_correction_transitions=12,
                          resumed_transport_cursors=learner_report['last_update_ids'],
                          resumed_raw_journal_audit=audit_raw_journals(output / 'online-episodes', resumed_online),
                          resumed_buffer_audit=audit_buffers(output / 'rl'))
    if args.layout == 'table_fixed_left':
        import numpy as np
        all_rows = []
        for directory in ('demos', 'online-episodes', 'eval-bc', 'eval-sac'):
            for session in (output / directory).rglob('session.json'):
                _, _, rows = episode_transitions(session.parent, allow_synthetic=True)
                all_rows.extend(rows)
        if not all_rows or any(np.any(row['actions'][6:]) or row['infos']['arm_sources']['right'] != 'hold'
                               for row in all_rows):
            raise AssertionError('Table task dispatched/recorded a right-arm action')
        report['parked_right_arm_audit'] = dict(status='passed', transitions=len(all_rows))
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
