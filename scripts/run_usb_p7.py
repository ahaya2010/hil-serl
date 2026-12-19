#!/usr/bin/env python3
"""Bind completed USB models, check interfaces, then run a frozen P7a comparison."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from evaluate_usb_p7 import ROOT, sha256, validate_seeds, write_json


def read(path):
    return json.loads(Path(path).read_text())


def checkpoint_record(path):
    path = Path(path).resolve()
    return dict(path=str(path), state_sha256=sha256(path/'state.msgpack'),
                metadata_sha256=sha256(path/'metadata.json'))


def training_history(root):
    sessions, visited = [], set()
    while root is not None:
        root = root.resolve()
        if root in visited:
            raise ValueError('Cyclic training provenance')
        visited.add(root)
        report, commit = read(root/'report.json'), read(root/'commit.json')
        parent = Path(report['parent_run']) if report.get('parent_run') else None
        previous = read(parent/'commit.json')['corrections'] if parent else 0
        sessions.append(dict(run=str(root), commit_sha256=sha256(root/'commit.json'),
                             intervention=report['config']['intervention'],
                             synthetic=report['config'].get('keyboard_test', False),
                             new_corrections=commit['corrections']-previous,
                             new_actor_steps=report['actor']['steps'], seconds=report['seconds']))
        root = parent
    corrections = {}
    for session in sessions:
        source = 'human' if session['intervention'] == 'keyboard' and not session['synthetic'] else session['intervention']
        corrections[source] = corrections.get(source, 0)+session['new_corrections']
    return dict(sessions=list(reversed(sessions)), corrections_by_source=corrections,
                total_wall_seconds_including_pauses=sum(s['seconds'] for s in sessions))


def bind_models(args, protocol):
    bc_root = args.run_dir/'bc-shared-001'
    bc_report = read(bc_root/'report.json')
    bc_config = read(bc_root/'config.json')
    expected = protocol['bc_training']
    if (bc_report['status'] != 'passed' or bc_report['final_update'] != expected['updates'] or
            bc_config['encoder_type'] != expected['encoder'] or
            bc_config['train']['sha256'] != protocol['train_sha256'] or
            bc_config['validation']['sha256'] != protocol['validation_sha256']):
        raise ValueError('BC run does not satisfy frozen protocol')
    for key, wanted in [('seed', expected['seed']), ('batch_size', expected['batch_size']),
                        ('bc_loss', expected['loss']), ('dropout_rate', expected['dropout']),
                        ('learning_rate', expected['learning_rate']), ('decay_steps', expected['decay_steps'])]:
        if bc_config[key] != wanted:
            raise ValueError(f'BC {key} differs from protocol')
    if bc_config.get('proprioception') is not None or not bc_config.get('image_augmentation', True):
        raise ValueError('BC preprocessing differs from matched encoder baseline')
    metrics = [json.loads(line) for line in (bc_root/'metrics.jsonl').read_text().splitlines()]
    candidates = [m for m in metrics if m['step'] > 0]
    selected = min(candidates, key=lambda m: m['normalized_action_mse'])
    if Path(bc_report['best_checkpoint']).name != f"step_{selected['step']:08d}":
        raise ValueError('BC checkpoint was not selected by validation only')
    policies = dict(random=dict(kind='random', privileged_geometry=False),
                    expert=dict(kind='expert', privileged_geometry=True),
                    bc_shared=dict(kind='bc', checkpoints={'shared': checkpoint_record(bc_report['best_checkpoint'])},
                                   training=dict(updates=bc_report['final_update'], seed=bc_config['seed'],
                                                 seconds=bc_report['seconds'], demonstration_transitions=bc_config['train']['transitions'])),
                    bc_dual_reference=dict(kind='bc', descriptive_only=True,
                        checkpoints={p: checkpoint_record(path) for p, path in [('A', args.bc_a), ('B', args.bc_b)]}))
    ranges, excluded = [], set()
    sac_configs = {}
    for name, root in [('sac_none', args.run_dir/'sac-none-001'),
                       ('sac_scripted', args.scripted_run), ('sac_human', args.human_run)]:
        report = read(root/'report.json')
        commit = read(root/'commit.json')
        config = commit['config']
        if report['status'] != 'passed' or commit['state_sha256'] != sha256(Path(commit['checkpoint'])/'state.msgpack'):
            raise ValueError('SAC training did not finish with a verified checkpoint')
        ranges.append([config['reset_seed_base'], config['reset_seed_base']+config['actor_steps']])
        sac_configs[name] = config
        manifest = read(Path(config['demo_path']).parent/'manifest.json')
        policies[name] = dict(kind='sac', descriptive_only=name == 'sac_human',
            checkpoints={'shared': checkpoint_record(commit['checkpoint'])},
            training=dict(seed=config['seed'], actor_steps=commit['actor_steps'],
                          outer_updates=commit['updates'], optimizer_updates=commit['state_step'],
                          correction_steps=commit['corrections'],
                          correction_fraction=commit['corrections']/commit['actor_steps'],
                          initial_demonstration_transitions=manifest['bc_exports']['train']['transitions'],
                          last_session_seconds=report['seconds'], source_run=str(root.resolve()),
                          history=training_history(root)))
        excluded.update(e['seed'] for e in manifest['episodes'])
    matched_keys = ('seed', 'actor_steps', 'learner_iterations', 'batch_size', 'training_starts',
                    'capacity', 'cta_ratio', 'publish_period', 'reset_seed_base', 'encoder_type',
                    'task_config_sha256', 'demo_sha256', 'buffer_period')
    a, b = sac_configs['sac_none'], sac_configs['sac_scripted']
    if any(a[k] != b[k] for k in matched_keys) or a['intervention'] != 'none' or b['intervention'] != 'scripted':
        raise ValueError('SAC none/scripted budgets or input provenance differ')
    if (a['actor_steps'] != protocol['sac_training']['actor_steps'] or
            a['learner_iterations'] != protocol['sac_training']['outer_updates']):
        raise ValueError('SAC budget differs from protocol')
    for policy in policies.values():
        for checkpoint in policy.get('checkpoints', {}).values():
            c = read(Path(checkpoint['path'])/'metadata.json')['config']
            if 'train' in c:
                manifest = read(Path(c['train']['path']).parent/'manifest.json')
                excluded.update(e['seed'] for e in manifest['episodes'])
    for path in (ROOT/'runs').rglob('config.json'):
        c = read(path)
        if 'reset_seed_base' in c and 'actor_steps' in c:
            ranges.append([c['reset_seed_base'], c['reset_seed_base']+c['actor_steps']])
    for path in (ROOT/'runs').rglob('seed_manifest.json'):
        if path.resolve() == (args.run_dir/'seed_manifest.json').resolve():
            continue
        m = read(path)
        for key in ('gate', 'collection_attempts', 'reserved_final_evaluation', 'seeds'):
            values = m.get(key, [])
            if isinstance(values, list) and all(type(value) is int for value in values):
                excluded.update(values)
    validate_seeds(protocol['conditions']['L1'], excluded | set(protocol['development_seeds']), ranges)
    return dict(protocol_sha256=sha256(args.run_dir/'protocol.json'), policies=policies,
                evaluator_sha256=sha256(ROOT/'scripts/evaluate_usb_p7.py'),
                excluded_dataset_seeds=sorted(excluded), training_reset_ranges=ranges,
                matched_sac_configuration_keys=list(matched_keys))


def matching_processes(output):
    """Find an already running evaluator after controller interruption."""
    matches = []
    for directory in Path('/proc').iterdir():
        if not directory.name.isdigit():
            continue
        try:
            command = (directory/'cmdline').read_bytes().decode().split('\0')
            if '--output' not in command or not any(Path(part).name == 'evaluate_usb_p7.py' for part in command):
                continue
            if Path(command[command.index('--output')+1]).resolve() == output.resolve():
                matches.append(directory)
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
    return matches


def run_phase(root, bindings, phase, workers, resume=False):
    def run_policy(name):
        output = root/phase/name
        log = root/f'{phase}-{name}.log'
        if resume and output.exists():
            while not (output/'report.json').exists():
                if not matching_processes(output):
                    raise RuntimeError(f'Incomplete {output} has no running evaluator; retain evidence and use a new run')
                time.sleep(2)
            report = read(output/'report.json')
            if (report['bindings_sha256'] != sha256(root/'bindings.json') or
                    report['protocol_sha256'] != sha256(root/'protocol.json') or report['policy'] != name):
                raise ValueError('Existing result provenance differs')
            print(f'{phase} {name}: retained {report["status"]}', flush=True)
            return name, 0 if report['status'] == 'completed' else 1
        command = [sys.executable, str(ROOT/'scripts/evaluate_usb_p7.py'),
                   '--protocol', str(root/'protocol.json'), '--bindings', str(root/'bindings.json'),
                   '--policy', name, '--output', str(output)]
        if phase == 'development':
            command.append('--development')
        environment = dict(os.environ, MUJOCO_GL='egl', JAX_PLATFORMS='cuda',
                           XLA_PYTHON_CLIENT_PREALLOCATE='false', PYTHONDONTWRITEBYTECODE='1')
        with log.open('x') as stream:
            result = subprocess.run(command, cwd=ROOT, env=environment, stdout=stream, stderr=subprocess.STDOUT)
        print(f'{phase} {name}: exit {result.returncode}', flush=True)
        return name, result.returncode

    results = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = [pool.submit(run_policy, name) for name in bindings['policies']]
        for future in as_completed(pending):
            name, code = future.result()
            results[name] = code
            write_json(root/f'{phase}-status.json', results)
    return results


def archive(root, protocol, bindings):
    reports = {name: read(root/'L1'/name/'report.json') for name in bindings['policies']}
    valid = all(r['status'] == 'completed' and len(r['episodes']) == 100 for r in reports.values())
    result = dict(status='completed' if valid else 'completed_with_errors', scope='P7a L1 only',
                  protocol_sha256=sha256(root/'protocol.json'), bindings_sha256=sha256(root/'bindings.json'),
                  policies={name: {key: report[key] for key in ('overall', 'by_station', 'engineering_target_met', 'wall_seconds')}
                            for name, report in reports.items()}, limitations=protocol['scope_limitations'])
    write_json(root/'report.json', result)
    lines = ['# USB A/B P7a：无接管独立插入评估', '',
             '每种策略使用相同的 100 个新 reset seed（A/B 各 50）。默认双相机、220 步上限；成功由物理几何和持续时间判定。', '',
             '| 策略 | 成功数 | A / B | 成功率 95% Wilson 区间 | 峰值力 N | 失败原因 |',
             '| --- | --- | --- | --- | --- | --- |']
    for name in protocol['policy_names']:
        report = reports[name]
        s, p = report['overall'], report['by_station']
        low, high = s['success_wilson95']
        reasons = ', '.join(f'{k}: {v}' for k, v in s['termination_counts'].items() if k != 'success') or '无'
        peak = f"{s['peak_force_max_N']:.2f}" if s['peak_force_max_N'] is not None else 'N/A'
        lines.append(f"| {name} | {s['successes']}/100 | {p['A']['successes']}/50, {p['B']['successes']}/50 | {low:.1%}–{high:.1%} | {peak} | {reasons} |")
    lines += ['', '训练预算和来源：', '',
              '| 策略 | 环境步 | optimizer 更新 | scripted / human 纠正步 | 训练 wall 秒 |',
              '| --- | --- | --- | --- | --- |']
    bc = bindings['policies']['bc_shared']['training']
    lines.append(f"| bc_shared | 离线，18,977 个示范 transition | {bc['updates']} | 0 / 0 | {bc['seconds']:.1f} |")
    for name in ('sac_none', 'sac_scripted', 'sac_human'):
        training = bindings['policies'][name]['training']
        h = training['history']
        c = h['corrections_by_source']
        lines.append(f"| {name} | {training['actor_steps']} | {training['optimizer_updates']} | {c.get('scripted', 0)} / {c.get('human', 0)} | {h['total_wall_seconds_including_pauses']:.1f} |")
    lines += ['', '本轮是单训练 seed 的 L1 工程评估。区间反映测试场景采样，不覆盖不同训练 seed 的差异。', '',
              'BC wall 为训练循环耗时；SAC 为累计各会话进程耗时，包含启动、暂停及人的操作等待。初始示范均为 18,977 个 transition；实际纠正来源在绑定文件中逐会话记录。', '',
              'expert 使用真实孔座几何，是特权专家基线；所有模型评估均无人工或脚本接管。SAC none/scripted 的交互与更新预算一致。', '',
              'bc_dual_reference 是原有分孔模型，编码器与归一化不同；sac_human 经历额外更新及偏置练习场景，两者只作描述性参考。', '',
              'P7b 三种子长训练、L2/相机/光照/夹持偏置迁移诊断、state-only 重训对照尚未完成。本轮不能证明真机能力或完整 A/B 搬运、拔出和 20 次连续循环。', '',
              '原始记录：protocol.json、bindings.json、每策略 report.json / 每回合 JSONL / 首个 A 与 B 双相机视频。', '']
    (root/'README.md').write_text('\n'.join(lines))
    return valid


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--scripted-run', type=Path, required=True)
    p.add_argument('--human-run', type=Path, required=True)
    p.add_argument('--bc-a', type=Path, required=True)
    p.add_argument('--bc-b', type=Path, required=True)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--resume', action='store_true', help='Keep bound models and attach to unfinished evaluators; never overwrite episodes')
    args = p.parse_args()
    if not 1 <= args.workers <= 7:
        p.error('workers must be 1..7')
    args.run_dir = args.run_dir.resolve()
    protocol = read(args.run_dir/'protocol.json')
    if args.resume:
        bindings = read(args.run_dir/'bindings.json')
        current = bind_models(args, protocol)
        if bindings != current:
            raise ValueError('Models, evaluator or protocol changed since binding')
    else:
        if (args.run_dir/'bindings.json').exists():
            raise ValueError('Run already bound; use --resume to retain existing results')
        bindings = bind_models(args, protocol)
        write_json(args.run_dir/'bindings.json', bindings)
    if any(run_phase(args.run_dir, bindings, 'development', args.workers, args.resume).values()):
        raise RuntimeError('Interface preflight failed; final seeds were not evaluated')
    run_phase(args.run_dir, bindings, 'L1', args.workers, args.resume)
    return 0 if archive(args.run_dir, protocol, bindings) else 1


if __name__ == '__main__':
    sys.exit(main())
