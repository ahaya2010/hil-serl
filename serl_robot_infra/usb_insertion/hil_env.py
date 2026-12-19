"""Manual-label Gym environment used identically by demonstrations and HIL actor."""

from pathlib import Path
import shutil
import time
import uuid

import gymnasium as gym
import numpy as np

from .hil_backend import FR3Backend, SyntheticBackend
from .hil_contract import SCHEMA, contract, digest, spaces
from .hil_controls import HELP, Takeover, TerminalKeys
from .hil_data import Journal


class OperatorExit(RuntimeError):
    pass


class PreheldHILEnv(gym.Env):
    episode_atomic_io = True

    def __init__(self, config=None, *, spec_only=False, mode='online', keys=None, backend=None):
        self.action_space, self.observation_space = spaces()
        self.config, self.spec_only, self.mode = config, spec_only, mode
        if mode not in ('collect', 'online', 'evaluate'):
            raise ValueError('Invalid operation mode')
        self.keys, self.backend = keys, backend
        self.journal = None
        self.running = False
        self.policy_version = 0
        self.last_episode = None

    def _open(self):
        if self.spec_only:
            raise RuntimeError('Spec-only environment cannot operate devices')
        if self.keys is None:
            self.keys = TerminalKeys()
        if self.backend is None:
            self.backend = (SyntheticBackend if self.config['backend']=='synthetic' else FR3Backend)(self.config)
        self.backend.prepare()

    def _takeover(self, collection=False):
        return Takeover(collection=collection, hold_button_index=self.config['hold_button_index'],
                        stop_button_index=self.config['stop_button_index'])

    def _jog(self):
        directory = Path(self.config['output_dir']) / ('reset-' + uuid.uuid4().hex)
        directory.mkdir(parents=True, exist_ok=False)
        controller = self._takeover(collection=True)
        print('复位遥操作：先松左键，再按住左键移动；r 结束复位。此段不进入训练。', flush=True)
        try:
            self.backend.start(directory)
            deadline = time.monotonic() + .05
            while True:
                time.sleep(max(0, deadline-time.monotonic()))
                deadline = time.monotonic()+.05
                events = self.keys.poll()
                if any(k in events for k in ('q', 'x', 'r')):
                    if 'q' in events:
                        raise OperatorExit('Operator quit')
                    return
                self.backend.observe()  # Keep the same sensor freshness checks during resetting.
                action, _, _ = controller.select(np.zeros(6), self.backend.mouse(), events, time.monotonic_ns())
                self.backend.command(action)
        finally:
            self.backend.stop()

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if self.running:
            self._abort('reset_requested_during_episode')
        self._open()
        print(HELP, flush=True)
        print('READY：回合外。先摆好起始位置并夹住插头，再按 s；r 进入手动复位。', flush=True)
        while True:
            events = self.keys.poll()
            if 'q' in events:
                raise OperatorExit('Operator quit')
            if 'c' in events or 'o' in events:
                self.backend.gripper('open' if 'o' in events else 'close')
                print('夹爪指令已提交；完成后再开始。', flush=True)
            if 'r' in events:
                self._jog()
                print('回合外：c/o 夹爪，r 再次复位，s 开始。', flush=True)
            if 's' in events:
                if getattr(self.backend, 'gripper_busy', False):
                    print('夹爪仍在运动，请等待完成后再按 s。', flush=True)
                else:
                    break
            if hasattr(self.backend, 'check'):
                self.backend.check()
            time.sleep(.02)
        if callable(getattr(self, 'before_start', None)):
            self.before_start()  # Apply/compile received policy while control is still stopped.
        episode_id = self.config['task'] + '-' + time.strftime('%Y%m%d-%H%M%S') + '-' + uuid.uuid4().hex[:8]
        directory = Path(self.config['output_dir']) / episode_id
        task_contract = contract(self.config)
        self.journal = Journal(directory, dict(hil_schema=SCHEMA, episode_id=episode_id,
            mode=self.mode, simulated=self.backend.simulated, motion_enabled=not self.backend.simulated,
            contract=task_contract, contract_sha256=digest(task_contract),
            gripper_source='measured' if not self.backend.simulated else 'synthetic'))
        self.last_episode = directory
        self.controller = self._takeover(collection=self.mode=='collect')
        if self.mode == 'evaluate':
            self.controller.mode = 'policy'
        self.steps = self.human_steps = 0
        try:
            self.backend.start(directory)
            # Avoid an initial command burst against the native 20 ms minimum.
            time.sleep(.025)
            self.obs, self.meta, self.raw = self.backend.observe()
            self.started = time.monotonic()
            self.running = True
        except BaseException:
            self._abort('startup_failure')
            raise
        print(f'RECORDING {episode_id} | {self.controller.mode} | 自动保存 {directory}', flush=True)
        return self.obs, dict(succeed=False, episode_id=episode_id)

    def _label(self):
        print('已停止机械臂。请按 y 成功 / f 失败；x 废弃；q 废弃并退出。', flush=True)
        while True:
            events = self.keys.poll()
            if 'q' in events or 'x' in events:
                raise OperatorExit('Unlabelled episode discarded')
            if 'y' in events or 'f' in events:
                return 'failure' if 'f' in events else 'success'
            time.sleep(.02)

    def step(self, policy_action):
        if not self.running:
            raise RuntimeError('Start/reset an episode before stepping')
        try:
            return self._step(policy_action)
        except BaseException as error:
            self._abort(f'{type(error).__name__}: {error}')
            raise

    def _step(self, policy_action):
        events = self.keys.poll()
        if 'q' in events or 'x' in events:
            raise OperatorExit('Operator quit/discarded current episode')
        if 'c' in events or 'o' in events:
            print('预夹持任务：回合内夹爪保持固定；结束后用 c/o。', flush=True)
        start_ns = self.meta['timing']['decision_monotonic_ns']
        if time.monotonic_ns()-start_ns > 50_000_000:
            raise TimeoutError('Policy/input latency exceeded one 50 ms observation period')
        previous_mode = self.controller.mode
        action, source, control = self.controller.select(policy_action, self.backend.mouse(), events, time.monotonic_ns())
        if previous_mode != self.controller.mode or control.get('handback_rejected'):
            print('控制模式：' + self.controller.mode + ('；交还失败，请松键回中' if control.get('handback_rejected') else ''), flush=True)
        if 'y' in events or 'f' in events:
            # Labelling ends motion; it must not dispatch one extra policy increment.
            action = np.zeros(6, np.float32)
            control['terminal_hold'] = True
        command = self.backend.command(action)
        if command.get('workspace_limited'):
            print('已到配置边界，目标保持；接管后反向退回。', flush=True)
        time.sleep(max(0, (start_ns+50_000_000-time.monotonic_ns())/1e9))
        next_obs, next_meta, next_raw = self.backend.observe()
        end_ns = next_meta['timing']['decision_monotonic_ns']
        if not 35 <= (end_ns-start_ns)/1e6 <= 75:
            raise TimeoutError('Non-contiguous 20 Hz transition; inspect runtime timing')
        self.steps += 1
        self.human_steps += int(source=='human')
        timeout = (self.steps >= round(self.config['max_episode_seconds']*20)
                   or time.monotonic()-self.started >= self.config['max_episode_seconds'])
        terminal = timeout or 'y' in events or 'f' in events
        outcome = None
        if terminal:
            # Stop before waiting for labels/disk/network and before env.reset.
            self.backend.stop()
            outcome = ('failure' if 'f' in events else 'success') if ('y' in events or 'f' in events) else self._label()
        reward = float(outcome=='success')
        meta = dict(**next_meta, observation_timing=self.meta['timing'], command=command,
                    action_source=source, policy_version=self.policy_version, control=control,
                    terminal=terminal, outcome=outcome,
                    label_source=('synthetic_operator' if self.backend.simulated else 'human') if terminal else None,
                    timeout=timeout, policy_proposed=np.asarray(policy_action).tolist())
        self.journal.append(self.obs, action, next_obs, meta, next_raw)
        self.obs, self.meta, self.raw = next_obs, next_meta, next_raw
        info = dict(succeed=bool(reward), executed_action=action.copy(), action_source=source,
                    episode_id=self.last_episode.name, policy_version=self.policy_version,
                    timeout=timeout, assisted=self.human_steps > 0)
        if source=='human':
            info['intervene_action'] = action.copy()
        if terminal:
            self.journal.finish(outcome, 'time_limit_human_label' if timeout else 'human_label')
            self.running = False
            print(f'SAVED {outcome} | {self.steps} transitions | 人工 {self.human_steps} | {self.last_episode}', flush=True)
        elif self.steps % 100 == 0:
            if shutil.disk_usage(self.last_episode).free < 2_000_000_000:
                raise RuntimeError('Less than 2 GB free disk space')
            print(f'{self.steps/20:.1f}s | {source} | 人工 {self.human_steps}/{self.steps}', flush=True)
        # Finite-horizon task: explicit failure/timeout is a terminal MDP state.
        return next_obs, reward, terminal, False, info

    def _abort(self, reason):
        try:
            if self.backend:
                self.backend.stop()
        finally:
            self.running = False
            if self.journal and not self.journal.finished:
                self.journal.finish('aborted', reason)

    def close(self):
        try:
            if self.running or (self.journal and not self.journal.finished):
                self._abort('closed_before_label')
        finally:
            try:
                if self.backend:
                    self.backend.close()
            finally:
                if self.keys:
                    self.keys.close()
