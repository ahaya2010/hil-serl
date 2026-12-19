"""Terminal commands and latched takeover, independent of display/HID/robots."""

from collections import deque
import os
import select
import sys
import termios
import time
import tty

import numpy as np

from .mouse import MouseGate


HELP = ('s 开始 | r 复位遥操作/结束复位 | c 闭爪 / o 开爪（回合外） | '
        't 或鼠标左键 接管 | p 交还策略（先松键、旋钮回中） | '
        '空格 人工保持 | y 成功 / f 失败 | x 废弃回合 | q 退出')


class TerminalKeys:
    """cbreak is scoped and always restored, including exceptions/Ctrl-C."""

    def __init__(self):
        if not sys.stdin.isatty():
            raise RuntimeError('Interactive operation requires a terminal; use --scripted for offline checks')
        self.fd = sys.stdin.fileno()
        self.saved = termios.tcgetattr(self.fd)
        self._escape = ''
        tty.setcbreak(self.fd)

    def poll(self):
        keys = []
        while select.select([self.fd], [], [], 0)[0]:
            # Read bytes directly: TextIO buffering can otherwise strand the
            # tail of an arrow sequence after select reports an empty fd.
            data = os.read(self.fd, 4096)
            if not data:
                raise EOFError('Operator terminal closed')
            for byte in data:
                key = chr(byte)
                if key == '\x1b':
                    self._escape = key
                elif self._escape == '\x1b':
                    self._escape = key if key in ('[', 'O') else ''
                    if not self._escape:
                        keys.append(key.lower())
                elif self._escape:
                    # CSI (ESC [ A/B) and application mode (ESC O A/B).
                    # Consume other escape sequences, including their digits,
                    # so e.g. Delete cannot accidentally select an arm.
                    if '@' <= key <= '~':
                        if key in ('A', 'B'):
                            keys.append('up' if key == 'A' else 'down')
                        self._escape = ''
                else:
                    keys.append(key.lower())
        return keys

    def close(self):
        if self.saved is not None:
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self.saved)
            self.saved = None


class InjectedKeys:
    """Explicitly injected events for offline tests; never reads a device."""

    def __init__(self):
        self.events = deque()

    def push(self, *keys):
        self.events.extend(keys)

    def poll(self):
        events = list(self.events)
        self.events.clear()
        return events

    def close(self):
        pass


class Takeover:
    def __init__(self, *, collection=False, hold_button_index=1, stop_button_index=0):
        self.collection = collection
        self.gate = MouseGate(hold_button_index=hold_button_index,
                              stop_button_index=stop_button_index)
        self.mode = 'human'  # Every episode starts under operator control.
        self.segment = 0

    def select(self, policy, mouse, keys, now_ns):
        policy = np.asarray(policy, np.float32)
        if policy.shape != (6,) or not np.isfinite(policy).all():
            raise ValueError('Policy must return six finite normalized actions')
        proposed, human, reason = self.gate.select(mouse, now_ns)
        if reason in ('stop_button', 'invalid_input_time', 'stale_motion'):
            raise RuntimeError('Mouse input stopped: ' + reason)
        previous = self.mode
        pressed = bool(mouse.buttons[self.gate.hold_button_index])
        # Human request takes priority when p and a takeover arrive together.
        if pressed or 't' in keys or ' ' in keys:
            self.mode = 'human'
        elif 'p' in keys and not self.collection:
            if np.any(proposed) or not self.gate.released:
                self.mode = 'human'
                self.segment += int(previous != self.mode)
                return np.zeros(6, np.float32), 'human', dict(
                    mode='human', handback_rejected=True, segment=self.segment)
            self.mode = 'policy'
        if self.mode != previous:
            self.segment += 1
        action = human if self.mode == 'human' else np.clip(policy, -1, 1)
        # Space requests an immediate zero command even with left held.
        if ' ' in keys:
            action = np.zeros(6)
        return np.asarray(action, np.float32), self.mode, dict(
            mode=self.mode, segment=self.segment, input_reason=reason,
            buttons=list(mouse.buttons), motion_received_ns=mouse.motion_received_ns,
            packet_received_ns=mouse.packet_received_ns)


class ScriptedOperator:
    """Eight-step synthetic integration exercise; never enabled for hardware."""

    def __init__(self, env):
        if env.config['backend'] != 'synthetic':
            raise ValueError('Scripted operator is synthetic-only')
        self.env = env
        self.ready_since = None

    def poll(self):
        if not self.env.running:
            if self.env.last_episode is not None:
                if self.ready_since is None:
                    self.ready_since = time.monotonic()
                # Exercise asynchronous parameter delivery during operator reset.
                if time.monotonic() - self.ready_since < 3:
                    return []
            return ['s']
        self.ready_since = None
        return {1: ['p'], 3: ['t'], 5: ['p'], 7: ['y']}.get(self.env.steps, [])

    def close(self):
        pass
