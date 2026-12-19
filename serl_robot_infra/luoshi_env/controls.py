"""Latched whole-pair takeover and calibrated per-arm SpaceMouse axes."""

import time

import numpy as np

from usb_insertion.hil_controls import InjectedKeys, TerminalKeys
from usb_insertion.mouse import MouseGate
from .contract import ARMS, finite

HELP = ('s 开始 | 1 左臂 / 2 右臂（回中切换） | t/鼠标使能键 接管双臂 | '
        'p 交还策略（松键回中） | 空格 保持 | y 成功 / f 失败 | '
        'r 回合外复位遥操 | c/o 回合外夹爪 | i 显式初始化所选夹爪 | x 废弃 | q 停止退出')


def map_axes(action, mapping, mode='all'):
    action = finite(action, (6,), 'mouse axes')
    value = action[mapping['axes']] * np.asarray(mapping['signs']) * np.asarray(mapping['gain'])
    rotation = np.asarray(mapping['base_R_input'])
    value = np.r_[rotation @ value[:3], rotation @ value[3:]]
    if mode == 'translation':
        value[3:] = 0
    elif mode == 'rotation':
        value[:3] = 0
    elif mode != 'all':
        raise ValueError('Unknown input mode')
    return np.clip(value, -1, 1).astype(np.float32)


class Takeover:
    def __init__(self, config, *, collection=False):
        self.config = config
        self.collection = collection
        self.mode = 'human'
        self.active_arm = config['initial_arm']
        self.epoch = self.takeover_id = 0
        self.gates = {arm: MouseGate(deadzone=config.get('deadzone', .08),
            deadzone_mode='continuous', hold_button_index=config['hold_button_index'],
            stop_button_index=config['stop_button_index']) for arm in ARMS}

    def select(self, policy, samples, keys, now_ns):
        policy = finite(policy, (12,), 'policy action')
        inputs = dict(samples)
        if self.config['mouse_count'] == 1:
            inputs = {arm: samples['left'] for arm in ARMS}
        proposed, enabled, reasons = {}, {}, {}
        for arm in ARMS:
            proposed[arm], enabled[arm], reasons[arm] = self.gates[arm].select(inputs[arm], now_ns)
            if reasons[arm] in ('stop_button', 'invalid_input_time', 'stale_motion'):
                raise RuntimeError('Mouse stopped: ' + arm + ':' + reasons[arm])
        neutral = not any(np.any(value) for value in proposed.values())
        pressed = any(s.buttons[self.config['hold_button_index']] for s in inputs.values())
        released = all(g.released for g in self.gates.values())
        previous, switched, rejected = self.mode, False, False
        requested = 'right' if '2' in keys else ('left' if '1' in keys else self.active_arm)
        if requested != self.active_arm:
            if neutral and not pressed:
                self.active_arm, switched, self.mode = requested, True, 'human'
            else:
                rejected = True
        if pressed or 't' in keys or ' ' in keys:
            self.mode = 'human'
        elif 'p' in keys and not self.collection and not switched:
            if neutral and released:
                self.mode = 'policy'
            else:
                self.mode, rejected = 'human', True
        if previous != self.mode or switched or ' ' in keys:
            self.epoch += 1
        if previous == 'policy' and self.mode == 'human':
            self.takeover_id += 1
        if self.mode == 'policy':
            action = np.clip(policy, -1, 1).astype(np.float32)
            sources = {arm: 'policy' for arm in ARMS}
        else:
            action = np.zeros(12, np.float32)
            sources = {arm: 'hold' for arm in ARMS}
            for i, arm in enumerate(ARMS):
                if self.config['mouse_count'] == 2 or arm == self.active_arm:
                    action[i*6:(i+1)*6] = map_axes(enabled[arm], self.config['mapping'][arm],
                                                  self.config.get('mode', 'all'))
                    if inputs[arm].buttons[self.config['hold_button_index']]:
                        sources[arm] = 'human'
        if ' ' in keys or switched:
            action[:] = 0
            sources = {arm: 'hold' for arm in ARMS}
        return action, self.mode, dict(mode=self.mode, active_arm=self.active_arm,
            arm_sources=sources, control_epoch=self.epoch, takeover_id=self.takeover_id,
            handback_rejected=rejected, switched=switched, input_reason=reasons,
            input_axes={arm: inputs[arm].action.tolist() for arm in ARMS},
            input_timestamps={arm: dict(motion_ns=inputs[arm].motion_received_ns,
                packet_ns=inputs[arm].packet_received_ns) for arm in ARMS})


class ScriptedOperator:
    """Eight-step synthetic plumbing exercise, including both arm selection modes."""
    def __init__(self, env):
        if env.config['backend'] != 'synthetic':
            raise ValueError('Scripted inputs are synthetic-only')
        self.env, self.ready_since = env, None

    def poll(self):
        env = self.env
        if not env.running:
            if env.last_episode is not None:
                if self.ready_since is None:
                    self.ready_since = time.monotonic()
                if time.monotonic() - self.ready_since < 3:
                    return []
            return ['s']
        self.ready_since = None
        env.backend.mouse_action[:] = 0
        env.backend.buttons = {arm: (0, 0) for arm in ARMS}
        if env.mode in ('collect', 'teleop'):
            if env.steps in (1, 2, 5, 6):
                env.backend.mouse_action[0] = .2
                buttons = [0, 0]
                buttons[env.config['teleop']['hold_button_index']] = 1
                env.backend.buttons['left'] = tuple(buttons)
            return {3: ['2'], 7: ['y']}.get(env.steps, [])
        return {0: ['p'], 2: ['t'], 5: ['p'], 7: ['y']}.get(env.steps, [])

    def close(self):
        pass
