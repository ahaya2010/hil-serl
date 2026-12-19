#!/usr/bin/env python3
"""Continue a verified USB checkpoint with real mouse or keyboard corrections."""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume-from', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--steps', type=int, default=2000, help='Additional transitions; Esc can finish early')
    parser.add_argument('--updates', type=int, default=200, help='Additional outer learner updates')
    parser.add_argument('--keyboard-mode', choices=['mouse', 'hold'], default='mouse')
    parser.add_argument('--mouse-scene', choices=['offset', 'original'], default='offset')
    parser.add_argument('--require-human-audit', action='store_true', help='Require the formal 20-segment gate')
    args = parser.parse_args()
    parent = args.resume_from.resolve()
    commit = json.loads((parent/'commit.json').read_text())
    config = commit['config']
    if config.get('exp_name') != 'usb_dual_online' or config.get('keyboard_test'):
        parser.error('Require a USB online checkpoint with no synthetic keyboard history')
    if min(args.steps, args.updates) < 1:
        parser.error('Additional transition and update budgets must be positive')
    run = (args.run_dir or parent.parent/('keyboard-' + datetime.now().strftime('%Y%m%d-%H%M%S'))).resolve()
    command = [sys.executable, str(ROOT/'scripts/reproduce_sim.py'),
               '--exp-name', 'usb_dual_online', '--demo-path', config['demo_path'],
               '--resume-from', str(parent), '--run-dir', str(run),
               '--intervention', 'keyboard', '--keyboard-mode', args.keyboard_mode,
               '--mouse-scene', args.mouse_scene,
               '--min-wall-seconds', '0', '--buffer-period', '1000',
               '--actor-steps', str(commit['actor_steps'] + args.steps),
               '--learner-iterations', str(commit['updates'] + args.updates)]
    for flag, key in [('seed', 'seed'), ('reset-seed-base', 'reset_seed_base'),
                      ('training-starts', 'training_starts'), ('batch-size', 'batch_size')]:
        command.extend(['--' + flag, str(config[key])])
    if config['intervention'] != 'keyboard':
        command.append('--handoff-to-keyboard')
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    library = str(Path(sys.executable).resolve().parents[1]/'lib')
    env['LD_LIBRARY_PATH'] = library + (':' + env['LD_LIBRARY_PATH'] if env.get('LD_LIBRARY_PATH') else '')
    print(f'真实人工接管目录：{run}', flush=True)
    if args.keyboard_mode == 'mouse':
        print('手动模式就绪后直接拖动 MOVE XY 和 DEPTH；点击 COARSE/FINE 切换精度。', flush=True)
        print('默认起点明显错开，到位后停住；结束后点击 NEXT 才切换回合。', flush=True)
        print('Tab 切换模型/手动模式，切换后 Space 解锁；默认不会自动运行模型。', flush=True)
    else:
        print('Space 开始，按住 Shift+运动字母键接管，松开交还模型。', flush=True)
        print('A：Shift+F 插入 / Shift+R 退回；B：Shift+A 插入 / Shift+D 退回。', flush=True)
    print('NEXT / RESET 切换回合；Esc 保存并自动核对记录。', flush=True)
    result = subprocess.run(command, cwd=ROOT, env=env)
    if result.returncode:
        return result.returncode
    if json.loads((run/'actor_summary.json').read_text())['steps'] == 0:
        print('本次没有执行动作；原保存点仍可使用，不计为新的真人验收。', flush=True)
        return 0
    env['JAX_PLATFORMS'] = 'cpu'
    flags = ['--require-human'] if args.require_human_audit else []
    for name, audit_flags in [('audit_sim_online.py', []), ('audit_sim_keyboard.py', flags)]:
        result = subprocess.run([sys.executable, str(ROOT/'scripts'/name), '--run-dir', str(run), *audit_flags],
                                cwd=ROOT, env=env)
        if result.returncode:
            print('会话已保存，但尚未通过完整真人验收；查看目录中的审计记录。', flush=True)
            return result.returncode
    print('动作、录像和训练数据已核对并保存；插入任务是否成功请另查终止记录。', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
