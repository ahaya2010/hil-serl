"""Finite flange -Z keyboard motion, expressed in the existing velocity contract."""

import math

import numpy as np

from .cartesian_control import InputArbiter, axes_action
from .motion import matrix, rotation_error

DISTANCE_M = .05


def retreat_plan(robot, settings):
    start = matrix(robot['tcp'])
    tool = matrix(robot['flange_T_tcp'])
    flange_rotation = start[:3, :3] @ tool[:3, :3].T
    direction_base = -flange_rotation[:, 2]
    direction = direction_base.copy()
    if settings['CONTROL_FRAME'] == 'world':
        direction = np.asarray(robot['world_to_base']).T @ direction
    elif settings['CONTROL_FRAME'] == 'tool':
        direction = start[:3, :3].T @ direction
    speed = np.asarray(settings['MAX_LINEAR_SPEED_M_S'])
    if np.any(speed <= 0):
        raise ValueError('Flange retreat requires positive translation speeds')
    # Bound the Euclidean speed as well as each configured axis speed.
    velocity = direction * float(np.min(speed))
    action = np.r_[velocity / (speed * settings['LINEAR_DIRECTION']), np.zeros(3)] * settings.get('RESET_SPEED_SCALE', 1.)
    distance = settings.get('RETREAT_DISTANCE_M', DISTANCE_M)
    if not np.isfinite(distance) or distance <= 0:
        raise ValueError('Retreat distance must be finite and positive')
    return dict(start_tcp=start.tolist(), flange_T_tcp=tool.tolist(),
                goal_base=(start[:3, 3] + distance * direction_base).tolist(),
                action=action.tolist())


def validate_retreat(plan, action, settings, world_to_base, home):
    planner = retreat_plan
    if plan.get('kind') == 'orientation':
        from .reset_orientation import orientation_plan
        if 'RESET_ORIENTATION_TARGET' not in settings:
            raise ValueError('Orientation reset is only configured in independent reset sessions')
        planner = orientation_plan
    elif plan.get('kind') in ('fixed_translation', 'fixed_orientation'):
        from .fixed_pose_reset import translation_plan, fixed_orientation_plan
        if 'MANUAL_RESET_TARGET' not in settings:
            raise ValueError('Fixed reset target is not configured')
        planner = translation_plan if plan['kind'] == 'fixed_translation' else fixed_orientation_plan
    elif plan.get('kind') is not None:
        raise ValueError('Unknown finite reset kind')
    expected = planner(dict(tcp=plan['start_tcp'], flange_T_tcp=plan['flange_T_tcp'],
                                 world_to_base=world_to_base), settings)
    if 'goal_rotation' in expected and not np.allclose(plan['goal_rotation'], expected['goal_rotation'], atol=1e-10, rtol=0):
        raise ValueError('Invalid taught reset rotation')
    goal = np.asarray(plan['goal_base'])
    if (goal.shape != (3,) or not np.isfinite(goal).all()
            or not np.allclose(goal, expected['goal_base'], atol=1e-10, rtol=0)
            or not np.allclose(action, expected['action'], atol=1e-10, rtol=0)):
        raise ValueError('Invalid flange retreat goal/action')
    start = matrix(plan['start_tcp'])
    goal_rotation = np.asarray(expected.get('goal_rotation', start[:3, :3]))
    if plan.get('kind') == 'fixed_translation':
        goal_rotation = matrix(settings['MANUAL_RESET_TARGET']['tcp_in_base'])[:3, :3]
    if (max(np.linalg.norm(start[:3, 3] - home[:3, 3]),
            np.linalg.norm(goal - home[:3, 3])) > settings['MAX_TRANSLATION_M']
            or max(rotation_error(start[:3, :3], home[:3, :3]),
                   rotation_error(goal_rotation, home[:3, :3])) > math.radians(settings['MAX_ROTATION_DEG'])):
        raise ValueError('Flange retreat exceeds reference SpaceMouse envelope')


class SessionArbiter(InputArbiter):
    """One retreat per key press; hold afterwards until explicit teleop/handback."""

    def __init__(self, mode, arms):
        super().__init__(mode, settings=next(iter(arms.values()))['settings'], arm_order=list(arms))
        self.arms = arms
        self.retreat = None
        self.last_r_ns = -1_000_000_000
        self.teleop_scale = 1.0
        self.fixed_reset = None
        self.last_fixed_reset = None

    def select(self, mouse, keys, now_ns, robots, policy_info=None, reset_plan=None):
        # Include RT-only crossings between two recorder updates.
        trigger = max([mouse.get('input_recovery', {}).get('started_ns', 0)] +
                      [r.get('input_recovery', {}).get('started_ns', 0) for r in robots.values()])
        mouse = dict(mouse, input_recovery=dict(started_ns=trigger))
        effective = list(keys)
        cancelled = any(k in keys for k in (' ', 't', 'p', *map(str, range(1, len(self.arm_order)+1))))
        if self.fixed_reset is not None and np.any(axes_action(mouse['axes'], self.settings['DEADZONE'])):
            cancelled = True
        notice = None
        if self.retreat is not None and cancelled:
            self.retreat = None
            self.epoch += 1
            notice = '后退已中止。'
            if self.fixed_reset is not None:
                self.fixed_reset.cancel()
                self.last_fixed_reset = dict(self.fixed_reset.result)
                self.fixed_reset = None
                notice = '固定位置复位已中止；保持位置，按 t 恢复遥操。'
        if 'r' in effective:
            repeated = now_ns - self.last_r_ns < 500_000_000
            self.last_r_ns = now_ns
            effective = [k for k in effective if k != 'r']
            if not cancelled and self.retreat is None and not repeated:
                if np.any(axes_action(mouse['axes'], self.settings['DEADZONE'])):
                    notice = '后退未启动：请先将鼠标回中，再按 r。'
                else:
                    effective.append('r')
        action, control = super().select(mouse, effective, now_ns, policy_info=policy_info)
        if control['input_recovery_hold'] or control['input_recovery_notice']:
            if self.fixed_reset is not None:
                self.fixed_reset.cancel()
                self.last_fixed_reset = dict(self.fixed_reset.result)
                self.fixed_reset = None
            self.retreat = None
            effective = []
            notice = control['input_recovery_notice']
        for key in keys:
            if key == 'down':
                self.teleop_scale = max(.01, self.teleop_scale * .7)
            elif key == 'up':
                self.teleop_scale = min(1., self.teleop_scale / .7)
        # Scale after deadzone/ownership checks, before packing the command
        # receipt. Policy and finite retreat retain their existing contract.
        if control['source'] == 'human':
            action = action * self.teleop_scale
        if 'r' in effective:
            arm = self.arm_order[self.selected_arm]
            settings = self.arms[arm]['settings']
            if reset_plan is None and 'MANUAL_RESET_TARGET' in settings:
                from .fixed_pose_reset import FixedPoseReturn
                self.fixed_reset = FixedPoseReturn(robots[arm], settings)
                reset_plan = self.fixed_reset.plan
            self.retreat = dict(arm=arm, **(reset_plan or retreat_plan(robots[arm], settings)))
            notice = (f'{arm}: 转到示教水平姿态；空格中止。' if self.retreat.get('kind') == 'orientation'
                      else f'{arm}: 沿当前法兰 -Z 后退 {settings.get("RETREAT_DISTANCE_M", DISTANCE_M) * 100:g} cm；空格中止。')
            if self.retreat.get('kind') == 'fixed_translation':
                notice = f'{arm}: 返回固定XYZ（不是再次后退）；保持当前朝向。'
            elif self.retreat.get('kind') == 'fixed_orientation':
                notice = f'{arm}: 固定XYZ已到位，恢复固定朝向。'
            if self.fixed_reset is not None:
                notice = f'{arm}: 返回示教固定XYZ，再恢复示教朝向；空格或推动鼠标中止。'
        if self.fixed_reset is not None:
            arm = self.retreat['arm']
            stage = self.fixed_reset.update(robots[arm], now_ns)
            self.last_fixed_reset = dict(self.fixed_reset.result)
            control['fixed_pose_reset'] = self.last_fixed_reset
            if stage == 'next':
                self.retreat = dict(arm=arm, **self.fixed_reset.plan)
                self.epoch += 1
                control['epoch'] = self.epoch
                notice = f'{arm}: 固定XYZ实测到位，开始恢复固定朝向。'
            elif stage == 'completed':
                result = self.fixed_reset.result
                notice = (f'{arm}: 固定复位实测到位并停稳；位置误差{result["position_error_m"]*1000:.3f}mm，'
                          f'角度误差{math.degrees(result["angle_error_rad"]):.4f}°。')
                self.fixed_reset = self.retreat = None
                action = np.zeros(6 * len(self.arm_order))
        if self.retreat is not None:
            arm = self.retreat['arm']
            target = matrix(robots[arm]['target_tcp'])
            rotation_done = ('goal_rotation' not in self.retreat or
                             rotation_error(target[:3, :3], np.asarray(self.retreat['goal_rotation'])) < 1e-7)
            if self.fixed_reset is None and np.linalg.norm(target[:3, 3] - self.retreat['goal_base']) < 1e-9 and rotation_done:
                self.retreat = None
                notice = '有限复位目标已到达，保持位置；按 t 恢复遥操。'
            else:
                action = np.zeros(6 * len(self.arm_order))
                index = self.arm_order.index(arm)
                action[index*6:(index+1)*6] = self.retreat['action']
                control['retreat'] = self.retreat
        control['operator_keys'] = list(keys)
        control['teleop_scale'] = self.teleop_scale
        if any(key in ('up', 'down') for key in keys):
            scale_notice = f'遥操作倍率 {self.teleop_scale:.1%}（平移/旋转；范围 1%–100%）。'
            notice = f'{notice} {scale_notice}' if notice else scale_notice
        control['operator_notice'] = notice
        return action, control
