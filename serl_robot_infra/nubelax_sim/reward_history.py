"""Causal, clock-aligned robot state history without task labels or geometry."""

import numpy as np
from collections import deque


class ControllerStateHistory:
    """Exact timestamp lookup of measured controller states; no task oracle input."""
    def __init__(self):
        self.states = deque(maxlen=512)
        self.times = deque(maxlen=512)
        self.start_time = None

    def clear(self):
        self.states.clear()
        self.times.clear()
        self.start_time = None

    def record(self, state, timestamp_ns):
        timestamp_ns = int(timestamp_ns)
        state = np.asarray(state, np.float32)
        if state.shape != (19,) or not np.isfinite(state).all():
            raise ValueError('Invalid measured controller state')
        if self.times and timestamp_ns < self.times[-1]:
            raise ValueError('Controller clock moved backwards without reset')
        if self.times and timestamp_ns == self.times[-1]:
            self.states[-1] = state.copy()
            return
        if self.start_time is None:
            self.start_time = timestamp_ns
        self.times.append(timestamp_ns)
        self.states.append(state.copy())

    def sample(self, length=5, period_s=.05):
        if not self.times or length < 1 or period_s <= 0:
            raise ValueError('Invalid controller history request')
        times = np.asarray(self.times, np.int64)
        targets = times[-1] + np.arange(1-length, 1)*int(round(period_s*1e9))
        targets = np.maximum(targets, self.start_time)
        indices = np.searchsorted(times, targets)
        if not np.array_equal(times[indices], targets):
            raise ValueError('Missing controller samples; interpolation is not permitted')
        return np.stack(self.states)[indices].copy()


def resample_state_history(states, timestamps_ns, length, period_s, interpolation='linear'):
    states = np.asarray(states, np.float64)
    timestamps = np.asarray(timestamps_ns, np.int64)
    if (length < 1 or period_s <= 0 or states.shape != (len(timestamps), 19) or
            not len(states) or np.any(np.diff(timestamps) < 0) or not np.isfinite(states).all()):
        raise ValueError('Invalid causal state history')
    relative_time = (timestamps - timestamps[-1]) * 1e-9
    targets = np.arange(1-length, 1) * period_s
    states = states.copy()
    states[:, 3:6] = np.unwrap(states[:, 3:6], axis=0)
    result = np.stack([np.interp(targets, relative_time, states[:, i]) for i in range(19)], axis=-1)
    if interpolation == 'hermite':
        # Measured TCP velocity avoids linear-interpolation bias near the depth
        # threshold while the tool is decelerating. No future samples are used.
        for i, target in enumerate(targets):
            right = int(np.searchsorted(relative_time, target, side='right'))
            if right == 0 or right >= len(states):
                continue
            left = right - 1
            dt = relative_time[right] - relative_time[left]
            u = (target-relative_time[left]) / dt
            result[i, :3] = ((2*u**3-3*u**2+1)*states[left, :3] +
                             (u**3-2*u**2+u)*dt*states[left, 6:9] +
                             (-2*u**3+3*u**2)*states[right, :3] +
                             (u**3-u**2)*dt*states[right, 6:9])
    elif interpolation != 'linear':
        raise ValueError('Unknown state history interpolation')
    return result.astype(np.float32)
