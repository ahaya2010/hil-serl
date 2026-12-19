"""Episode/reset sequencing; reuse the common recorder and finite retreat."""
from copy import copy
from datetime import datetime
import json
from pathlib import Path
import time

import numpy as np

from .cartesian_control import axes_action
from .motion import matrix, rotation_error
from .retreat import DISTANCE_M, retreat_plan
from usb_insertion.recording import atomic_json
from usb_insertion.hil_controls import TerminalKeys


class ResetCancelled(Exception):
    """An operator interrupted automatic reset; never advance to another demo."""


class AutomaticRetreat:
    """Trigger the existing r once, then require measured arrival and settling.

    Tolerances qualify completion only; they do not limit normal teleoperation.
    No policy, gripper command or new velocity parameter is introduced.
    """
    def __init__(self, arms):
        if len(arms) != 1:
            raise ValueError('Automatic reset requires exactly one configured arm')
        self.arm, spec = next(iter(arms.items()))
        self.settings = spec['settings']
        self.plan = None
        self.orientation_plan = None
        self.neutral_since = self.settled_since = None

    @property
    def active_plan(self):
        return self.orientation_plan or self.plan

    def update(self, mouse, keys, now_ns, robots):
        if keys:
            raise ResetCancelled('Automatic reset cancelled by keyboard')
        moving = np.any(axes_action(mouse['axes'], self.settings['DEADZONE']))
        if self.plan is None:
            if moving:
                self.neutral_since = None
                return [], False
            if self.neutral_since is None:
                self.neutral_since = now_ns
            if now_ns - self.neutral_since < 250_000_000:
                return [], False
            self.plan = retreat_plan(robots[self.arm], self.settings)
            return ['r'], False
        if moving:
            raise ResetCancelled('Automatic reset cancelled by SpaceMouse movement')
        row = robots[self.arm]
        plan = self.orientation_plan or self.plan
        actual, target, start = matrix(row['tcp']), matrix(row['target_tcp']), matrix(plan['start_tcp'])
        goal_rotation = np.asarray(plan.get('goal_rotation', start[:3, :3]))
        arrived = (np.linalg.norm(target[:3, 3] - plan['goal_base']) < 1e-6
                   and np.linalg.norm(actual[:3, 3] - plan['goal_base']) <= .001
                   and rotation_error(target[:3, :3], goal_rotation) < 1e-7
                   and rotation_error(actual[:3, :3], goal_rotation) <= .01
                   and max(map(abs, row['dq'])) < .01)
        if not arrived:
            self.settled_since = None
        elif self.settled_since is None:
            self.settled_since = now_ns
        settled = self.settled_since is not None and now_ns - self.settled_since >= 250_000_000
        if settled and self.orientation_plan is None and 'RESET_ORIENTATION_TARGET' in self.settings:
            from .reset_orientation import orientation_plan
            self.orientation_plan = orientation_plan(row, self.settings)
            self.settled_since = None
            return ['r'], False
        return [], settled


class AutomaticFixedReturn(AutomaticRetreat):
    """A confirmed post-trial r returns to the taught pose, without changing y reset."""
    def __init__(self, arms):
        super().__init__(arms)
        if 'MANUAL_RESET_TARGET' not in self.settings:
            raise ValueError('Confirmed fixed return requires a taught target')
        self.controller = None

    def update(self, mouse, keys, now_ns, robots):
        if keys:
            raise ResetCancelled('Fixed return cancelled by keyboard')
        moving = np.any(axes_action(mouse['axes'], self.settings['DEADZONE']))
        if self.controller is None:
            if moving:
                self.neutral_since = None
                return [], False
            if self.neutral_since is None:
                self.neutral_since = now_ns
            if now_ns - self.neutral_since < 250_000_000:
                return [], False
            from .fixed_pose_reset import FixedPoseReturn
            self.controller = FixedPoseReturn(robots[self.arm], self.settings)
            self.plan = self.controller.plan
            return ['r'], False
        if moving:
            raise ResetCancelled('Fixed return cancelled by SpaceMouse movement')
        stage = self.controller.update(robots[self.arm], now_ns)
        if stage == 'next':
            self.orientation_plan = self.controller.plan
            return ['r'], False
        return [], stage == 'completed'


class WithdrawThenFixedReturn(AutomaticFixedReturn):
    """Withdraw without rotating first; only then return to the taught fixed pose."""
    def __init__(self, arms):
        super().__init__(arms)
        withdrawal_arms = {arm: dict(spec, settings=dict(spec['settings'])) for arm, spec in arms.items()}
        for spec in withdrawal_arms.values():
            spec['settings'].pop('RESET_ORIENTATION_TARGET', None)
        self.withdrawal = AutomaticRetreat(withdrawal_arms)
        self.withdrawal_complete = False

    @property
    def active_plan(self):
        return super().active_plan if self.withdrawal_complete else self.withdrawal.active_plan

    def update(self, mouse, keys, now_ns, robots):
        if not self.withdrawal_complete:
            events, complete = self.withdrawal.update(mouse, keys, now_ns, robots)
            if not complete:
                return events, False
            self.withdrawal_complete = True
        return super().update(mouse, keys, now_ns, robots)


def success_reset_distance(config):
    return float(config.get('success_reset', {}).get('withdraw_distance_m', DISTANCE_M))


def success_reset_description(config):
    text = f"沿法兰 -Z 后退{success_reset_distance(config) * 100:g}cm"
    if config.get('success_reset', {}).get('kind') == 'withdraw_then_fixed':
        text += '，再返回与 r 相同的固定XYZ及朝向'
    return text


def robots_clean(report):
    robots = [child for name, child in report.get('children', {}).items() if name.startswith('robot:')]
    return bool(robots) and all(child.get('cleanup_confirmed') is True or
        (report.get('persistent_capture') and child.get('held_stationary') is True) for child in robots)


def next_phase(report, exit_code):
    """Require clean shutdown or a stationary persistent handoff before reset."""
    if exit_code or report.get('status') != 'passed':
        return 'stop'
    if report.get('termination_key') == 'q':
        return 'stop'
    if not report.get('export_committed') and not (report.get('persistent_capture')
            and report.get('persistence_queued') and report.get('held_stationary')):
        return 'stop'
    if not robots_clean(report):
        return 'stop'
    return 'reset' if report.get('outcome') == 'success' else 'manual'


def make_reset_args(args, output):
    """A reset has its own recording, with no learned policy, rewards or replay."""
    reset = copy(args)
    reset.batch_episode_index = None
    reset.output = Path(output)
    reset.command = reset.purpose = 'reset'
    reset.buffers = reset.checkpoint = reset.reward_acceptance = None
    reset.mode, reset.policy = 'online', 'hold'
    reset.policy_sampling, reset.policy_seed = 'deterministic', None
    reset.allow_experimental_policy = reset.evaluation = False
    reset.reset_after_trial = False
    reset.upload_success = False
    reset.auto_start = reset.auto_retreat = True
    reset.fixed_return = False
    reset.seconds = args.reset_seconds
    return reset


def reset_completed(report, exit_code):
    return (not exit_code and report.get('status') == 'passed' and robots_clean(report)
            and report.get('termination_reason') in ('automatic_retreat_complete', 'fixed_pose_reset_complete'))


def wait_for_resume():
    """Hold no device locks while the operator resets outside the dataset."""
    keys = TerminalKeys()
    try:
        while True:
            events = keys.poll()
            if 'q' in events:
                return False
            if 's' in events:
                return True
            time.sleep(.01)
    finally:
        keys.close()


def collect(args, config, *, recorder=None, resume=None):
    from .session_models import ReusableRecorder
    owned_recorder = recorder is None
    recorder = recorder or ReusableRecorder()
    resume = resume or wait_for_resume
    if config.get('task_objective') != 'insertion_only' or len(config['arm_order']) != 1:
        raise ValueError('Continuous collection requires single-arm insertion_only configuration')
    root = Path(args.data_root).resolve()
    batch = root / 'collections' / datetime.now().strftime('batch-%Y%m%d-%H%M%S-%f')
    batch.mkdir(parents=True, exist_ok=False)
    summary = dict(status='running', episodes=[], resets=[], configuration=str(args.config),
                   buffers=str(args.buffers), automatic_retreat=success_reset_description(config),
                   orientation_targets={arm: spec['reset_orientation_path']
                       for arm, spec in config.get('arms', {}).items() if spec.get('reset_orientation_path')})

    def save():
        atomic_json(batch / 'report.json', summary)

    auto_start = False
    save()
    failure_resume = 'f/x 后 r 确认复位，再按 s' if getattr(args, 'persistent_capture', False) else 'f/x 后需 s'
    print(f'连续采集：每条按 s；y 保存成功 → 独立{success_reset_description(config)} → 等待 s 开始下一条；{failure_resume}；q 退出。', flush=True)
    if summary['orientation_targets'] and config.get('success_reset', {}).get('kind') != 'withdraw_then_fixed':
        print('独立后退到位后还会恢复已示教水平姿态；两段完成后才等待下一条s。', flush=True)
    try:
        while not args.max_episodes or len(summary['episodes']) < args.max_episodes:
            trial = copy(args)
            trial.batch_episode_index = len(summary['episodes']) + 1
            trial.output = root / datetime.now().strftime('demo-%Y%m%d-%H%M%S-%f')
            trial.auto_start, trial.auto_retreat = auto_start, False
            trial.purpose, trial.mode, trial.policy = 'task', 'demo', 'none'
            print(f'准备采集：本批第 {trial.batch_episode_index} 条示教；回合目录：{trial.output}', flush=True)
            code = recorder(trial, config)
            report = json.loads((trial.output / 'report.json').read_text())
            phase = next_phase(report, code)
            summary['episodes'].append(dict(batch_episode_index=trial.batch_episode_index,
                                            run=str(trial.output), status=report['status'],
                                            outcome=report['outcome'], next_phase=phase))
            save()
            if phase == 'stop':
                summary['status'] = 'stopped'
                return code or 1
            auto_start = False
            if phase == 'reset':
                reset = make_reset_args(args, root / 'resets' / ('reset-' + trial.output.name))
                saved = '成功回合已交给后台保存' if report.get('persistence_queued') else '成功回合已保存'
                print(f'{saved}。请松开鼠标；开始独立{success_reset_description(config)}复位。任意键或鼠标移动中止。', flush=True)
                code = recorder(reset, config)
                result = json.loads((reset.output / 'report.json').read_text())
                summary['resets'].append(dict(run=str(reset.output), result=result))
                save()
                if not reset_completed(result, code):
                    summary['status'] = 'reset_incomplete'
                    return code or 1
                auto_start = False
                print('后退实测到位并停稳；下一回合须由你按 s 开始。', flush=True)
            else:
                if args.max_episodes and len(summary['episodes']) >= args.max_episodes:
                    break
                if getattr(args, 'persistent_capture', False):
                    from .rollout_reset import confirm_retreat
                    fixed = bool(config['arms'][config['arm_order'][0]].get('manual_reset_pose_path'))
                    if not args.scripted and not confirm_retreat(fixed, persistent=True):
                        summary['status'] = 'stopped_by_operator'
                        return 0
                    reset = make_reset_args(args, root / 'resets' / ('reset-' + trial.output.name))
                    reset.fixed_return = fixed
                    code = recorder(reset, config)
                    result = json.loads((reset.output / 'report.json').read_text())
                    summary['resets'].append(dict(run=str(reset.output), result=result))
                    if not reset_completed(result, code):
                        summary['status'] = 'reset_incomplete'
                        return code or 1
                    continue
                print('此回合非成功，已释放设备：可用独立 reset 程序手动复位，退出该程序后回到此终端按 s 继续；q 退出。', flush=True)
                summary['status'] = 'paused_for_manual_reset'
                save()
                if not getattr(args, 'scripted', False) and not resume():
                    summary['status'] = 'stopped_by_operator'
                    return 0
                summary['status'] = 'running'
                auto_start = True  # s was consumed by the device-free pause.
                save()
        summary['status'] = 'completed'
        return 0
    except BaseException as exc:
        summary.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        save()
        if owned_recorder and hasattr(recorder, 'close'):
            recorder.close()
        print(f'连续采集记录：' + str(batch / 'report.json'), flush=True)
