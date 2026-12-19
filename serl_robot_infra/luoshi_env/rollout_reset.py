"""Post-rollout reset orchestration; task labels, replay and timers stay closed."""
import json
import time
from copy import copy
from datetime import datetime
from pathlib import Path

from .retreat import DISTANCE_M
from .continuous_collection import make_reset_args, next_phase, reset_completed, success_reset_distance, success_reset_description
from usb_insertion.hil_controls import TerminalKeys
from usb_insertion.recording import atomic_json


def continuous_rollout(args, config, *, recorder=None, confirm=None):
    """Reuse warmed models; each new task still requires fresh s and p input."""
    from .session_models import ReusableRecorder

    owned_recorder = recorder is None
    if recorder is None and getattr(args, 'learner_output', None):
        from .rollout_learner import LearnerRecorder
        recorder = LearnerRecorder(args)
    recorder = recorder or ReusableRecorder()
    root = Path(args.output)
    batch = root / 'collections' / datetime.now().strftime('rollout-%Y%m%d-%H%M%S-%f')
    batch.mkdir(parents=True, exist_ok=False)
    summary = dict(status='running', checkpoint=str(args.checkpoint), episodes=[])
    try:
        while not args.max_episodes or len(summary['episodes']) < args.max_episodes:
            trial = copy(args)
            trial.batch_episode_index = len(summary['episodes']) + 1
            trial.output = root / datetime.now().strftime('online-%Y%m%d-%H%M%S-%f')
            trial.auto_start = trial.auto_retreat = trial.continuous = False
            print(f'准备采集：本批第 {trial.batch_episode_index} 条 rollout；回合目录：{trial.output}', flush=True)
            code = record_with_reset(trial, config, recorder=recorder, confirm=confirm)
            report = json.loads((trial.output / 'post-trial-reset.json').read_text())
            summary['episodes'].append(dict(batch_episode_index=trial.batch_episode_index,
                                            run=str(trial.output), exit_code=code,
                                            reset_status=report['status']))
            atomic_json(batch / 'report.json', summary)
            if code:
                summary['status'] = 'failed'
                return code
            if report['status'] != 'completed' or report.get('termination_key') not in ('y', 'f', 'x'):
                summary['status'] = 'stopped'
                return 0
            print('复位完成；模型已复用，下一轮仍等待 s 准备、p 启动策略。', flush=True)
        summary['status'] = 'completed'
        return 0
    except BaseException as exc:
        summary.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        atomic_json(batch / 'report.json', summary)
        if owned_recorder and hasattr(recorder, 'close'):
            recorder.close()


def confirm_retreat(fixed=False, persistent=False):
    """Wait for explicit reset; persistent batches retain their device locks."""
    destination = ('USB已完全拔出且返回固定示教位姿的路径无障碍' if fixed else
                   f'可沿当前法兰 -Z 后退{DISTANCE_M * 100:g}cm')
    state = '机械臂保持静止、后台保存中' if persistent else '设备已退出'
    print(f'失败/截断回合结束，{state}。确认{destination}后按 r；q 跳过复位并退出。', flush=True)
    keys = TerminalKeys()
    try:
        while True:
            events = keys.poll()
            if 'q' in events:
                return False
            if 'r' in events:
                return True
            time.sleep(.01)
    finally:
        keys.close()


def record_with_reset(args, config, *, recorder=None, confirm=None):
    """One task, at most one independent retreat; never starts a second task."""
    if (config.get('task_objective') != 'insertion_only' or len(config['arm_order']) != 1
            or args.mode != 'online' or args.policy != 'checkpoint'
            or getattr(args, 'purpose', 'task') != 'task'
            or getattr(args, 'reward_acceptance', None)):
        raise ValueError('Post-trial reset requires single-arm insertion-only checkpoint rollout with manual y/f/x outcomes')
    if not 0 < args.reset_seconds < float('inf'):
        raise ValueError('reset-seconds must be finite and positive')
    from .session import record
    fixed = bool(config.get('arms', {}).get(config['arm_order'][0], {}).get('manual_reset_pose_path'))
    recorder, confirm = recorder or record, confirm or (lambda: confirm_retreat(fixed=fixed, persistent=getattr(args, 'persistent_capture', False)))
    run = Path(args.output)
    summary = dict(schema='luoshi-post-trial-reset-v1', task_run=str(run.resolve()),
                   status='recording', reset_run=None, direction='flange_minus_z', distance_m=success_reset_distance(config),
                   orientation_targets={arm: spec['reset_orientation_path']
                       for arm, spec in config.get('arms', {}).items() if spec.get('reset_orientation_path')})
    try:
        code = recorder(args, config)
        report = json.loads((run/'report.json').read_text())
        phase = next_phase(report, code)
        key = report.get('termination_key')
        summary.update(task_exit_code=code, task_status=report['status'],
                       task_outcome=report['outcome'], termination_key=key)
        if phase == 'stop':
            summary['status'] = 'skipped_task_stop'
            return code or (0 if key == 'q' and report['status'] == 'passed' else 1)
        if phase == 'reset' and key == 'y':
            summary['authorization'] = 'successful_y_auto_reset'
        elif phase == 'manual' and key in ('f', 'x'):
            summary['status'] = 'awaiting_confirmation'
            atomic_json(run/'post-trial-reset.json', summary)
            if not confirm():
                summary['status'] = 'skipped_by_operator'
                return 0
            summary['authorization'] = 'operator_confirmed_r'
        else:
            summary['status'] = 'skipped_no_y_f_x'
            print('本回合不是正常 y/f/x 结束；未启动复位，可使用独立 reset 入口。', flush=True)
            return code
        reset = make_reset_args(args, run.parent/'resets'/('reset-'+run.name))
        reset.fixed_return = fixed and summary['authorization'] == 'operator_confirmed_r'
        summary['reset_kind'] = 'fixed_pose' if reset.fixed_return else config.get('success_reset', {}).get('kind', 'retreat_then_horizontal')
        summary.update(status='resetting', reset_run=str(reset.output.resolve()))
        atomic_json(run/'post-trial-reset.json', summary)
        destination = '返回固定示教位置及姿态' if reset.fixed_return else success_reset_description(config)
        print(f'任务采样已结束；请松开鼠标。{destination}，任意键或运动中推鼠标可中止。', flush=True)
        reset_code = recorder(reset, config)
        result = json.loads((reset.output/'report.json').read_text())
        complete = reset_completed(result, reset_code)
        summary.update(status='completed' if complete else 'reset_incomplete',
                       reset_exit_code=reset_code, reset_result=result)
        print('复位实测到位并停稳；本回合结束。连续入口会准备下一轮，仍需你按 s、p。' if complete else
              '复位未完成：停止本次流程，请查看复位报告；不会自动重试后退。', flush=True)
        return 0 if complete else (reset_code or 1)
    except BaseException as exc:
        summary.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                       error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        if run.is_dir():
            atomic_json(run/'post-trial-reset.json', summary)
            from .episode_upload import maybe_enqueue
            maybe_enqueue(args)
