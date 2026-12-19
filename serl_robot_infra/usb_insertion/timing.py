"""Causal sensor selection on one host's CLOCK_MONOTONIC timeline.

Receipt alignment does not establish exposure synchronization. Device clocks
are retained verbatim; timestamps from different device domains are not mixed.
"""

from collections import deque
from dataclasses import dataclass
from threading import Lock

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


class TimingError(ValueError):
    pass


class CameraTimingError(TimingError):
    """Recoverable image availability; never used for stale robot feedback."""

    def __init__(self, message, **details):
        super().__init__(message)
        self.details = details


class CameraPause:
    """Bounded pause until three fresh image pairs AND a settled arm are seen."""

    def __init__(self, timeout_s=3.):
        self.timeout_ns = int(timeout_s * 1e9)
        self.active = None
        self.events = []
        self.good_ticks = 0
        self.previous_ids = None

    def observe(self, cutoff_ns, *, error=None, frames=None, settled=False):
        if error is not None:
            if self.active is None:
                self.active = dict(started_monotonic_ns=cutoff_ns, skipped_ticks=0,
                                   hold_commands_acknowledged=0, reason=str(error),
                                   first_error_details=error.details)
                self.events.append(self.active)
            self.active.update(last_error=str(error), last_error_details=error.details)
            self.good_ticks, self.previous_ids = 0, None
        elif self.active is not None:
            ids = {key: frame.sequence for key, frame in frames.items()}
            fresh = self.previous_ids is None or all(
                value != self.previous_ids.get(key) for key, value in ids.items())
            self.good_ticks = self.good_ticks + 1 if fresh else 0
            self.previous_ids = ids
            if self.good_ticks >= 3 and settled:
                event = self.active
                event.update(recovered_monotonic_ns=cutoff_ns,
                             duration_ms=(cutoff_ns-event['started_monotonic_ns'])/1e6)
                self.active = None
                return event
        if self.active is not None and cutoff_ns-self.active['started_monotonic_ns'] >= self.timeout_ns:
            raise TimingError(f'Camera recovery exceeded {self.timeout_ns/1e9:g} s: '
                              f'{self.active["last_error"]}')
        return None

    def held(self, command):
        if self.active is None:
            raise ValueError('No active camera pause')
        if (not command.get('accepted') or command.get('enabled')
                or np.any(command.get('action'))):
            raise ValueError('Camera pause requires acknowledged zero/disabled input')
        self.active.setdefault('first_command_sequence', command['sequence'])
        self.active['last_command_sequence'] = command['sequence']
        self.active['skipped_ticks'] += 1
        self.active['hold_commands_acknowledged'] += 1
        self.active['last_hold_ack'] = command


class ObservationPause:
    """Provenance for omitted rows, including combined operator/camera pauses."""

    def __init__(self):
        self.active = None
        self.events = []

    def skip(self, cutoff_ns, command, reason):
        if (not command.get('accepted') or command.get('enabled')
                or np.any(command.get('action'))):
            raise ValueError('Observation pause requires acknowledged zero/disabled input')
        if self.active is None:
            self.active = dict(started_monotonic_ns=cutoff_ns, skipped_ticks=0,
                               hold_commands_acknowledged=0, reasons=[],
                               first_command_sequence=command['sequence'])
            self.events.append(self.active)
        event = self.active
        if reason not in event['reasons']:
            event['reasons'].append(reason)
        event['last_command_sequence'] = command['sequence']
        event['skipped_ticks'] += 1
        event['hold_commands_acknowledged'] += 1
        event['last_hold_ack'] = command

    def resume(self, cutoff_ns):
        event = self.active
        if event is not None:
            event.update(recovered_monotonic_ns=cutoff_ns,
                         duration_ms=(cutoff_ns-event['started_monotonic_ns'])/1e6)
            self.active = None
        return event


@dataclass(frozen=True)
class Sample:
    source: str
    sequence: int
    received_ns: int
    device_time: float
    device_clock: str
    data: dict

    def __post_init__(self):
        if (not self.source or type(self.sequence) is not int or self.sequence < 0
                or type(self.received_ns) is not int or self.received_ns <= 0
                or not np.isfinite(self.device_time) or not self.device_clock):
            raise TimingError('Invalid sample identity or timestamp')

    def metadata(self):
        return dict(source=self.source, sequence=self.sequence,
                    host_received_monotonic_ns=self.received_ns,
                    device_time=self.device_time, device_clock=self.device_clock)


class SensorBuffer:
    """Bounded history, with a single consistent snapshot across sensor workers."""

    def __init__(self, capacity=512):
        if capacity < 2:
            raise ValueError('Buffer needs at least two samples')
        self.capacity = capacity
        self._samples = {}
        self._lock = Lock()

    def append(self, sample):
        # Callers transfer ownership of data: do not mutate arrays after append.
        with self._lock:
            queue = self._samples.setdefault(sample.source, deque(maxlen=self.capacity))
            if queue:
                previous = queue[-1]
                if (sample.sequence <= previous.sequence
                        or sample.received_ns <= previous.received_ns
                        or sample.device_clock != previous.device_clock
                        or sample.device_time <= previous.device_time):
                    raise TimingError(
                        f'{sample.source}: repeated/backward time, ID or clock reset; '
                        f'sequence {previous.sequence}->{sample.sequence}, '
                        f'host_ns {previous.received_ns}->{sample.received_ns}, '
                        f'device_time {previous.device_time}->{sample.device_time}, '
                        f'clock {previous.device_clock}->{sample.device_clock}')
            queue.append(sample)

    def snapshot(self, cutoff_ns):
        with self._lock:
            return {key: [s for s in values if s.received_ns <= cutoff_ns]
                    for key, values in self._samples.items()}

    def clear_source(self, source):
        """Reset a stopped producer's clock/history without disturbing other workers."""
        with self._lock:
            self._samples.pop(source, None)


def bracket_state(states, image_ns, max_gap_ns):
    """Bracket image receipt using measured states available by decision time.

    This is a diagnostic state at image *receipt*, not at camera exposure.
    Never extrapolate across missing packets or silently choose a future state.
    """
    before = next((s for s in reversed(states) if s.received_ns <= image_ns), None)
    after = next((s for s in states if s.received_ns >= image_ns), None)
    if before is None or after is None:
        raise TimingError('Image receipt lacks a measured-state bracket')
    gap = after.received_ns - before.received_ns
    if gap > max_gap_ns:
        raise TimingError('Measured-state bracket gap exceeds limit')
    alpha = 0. if gap == 0 else (image_ns - before.received_ns) / gap
    # Interpolate measured pose on SE(3), not quaternion coefficients or Euler angles.
    result = {}
    for key in ('q', 'dq', 'O_F_ext_hat_K', 'K_F_ext_hat_K'):
        if key in before.data and key in after.data:
            a, b = np.asarray(before.data[key]), np.asarray(after.data[key])
            if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
                raise TimingError(f'Invalid state field {key}')
            result[key] = ((1 - alpha) * a + alpha * b).tolist()
    if 'O_T_EE' in before.data and 'O_T_EE' in after.data:
        poses = [np.asarray(s.data['O_T_EE']).reshape(4, 4, order='F') for s in (before, after)]
        if not all(np.isfinite(p).all() for p in poses):
            raise TimingError('Invalid measured pose')
        pose = poses[0].copy()
        pose[:3, 3] = (1 - alpha) * poses[0][:3, 3] + alpha * poses[1][:3, 3]
        pose[:3, :3] = Slerp([0, 1], Rotation.from_matrix(
            np.stack([p[:3, :3] for p in poses])))(alpha).as_matrix()
        result['O_T_EE'] = pose.flatten(order='F').tolist()
    return dict(before=before.metadata(), after=after.metadata(), alpha=alpha,
                before_raw=before.data, after_raw=after.data,
                bracket_gap_ms=gap / 1e6, state_at_image_receipt=result)


class Aligner:
    """Select actual observations, without sleeping for the next camera frame."""

    def __init__(self, cameras=('wrist_1', 'side_policy'), camera_age_ms=80.,
                 state_age_ms=25., camera_skew_ms=40., state_gap_ms=30.):
        thresholds = (camera_age_ms, state_age_ms, camera_skew_ms, state_gap_ms)
        if not cameras or not all(np.isfinite(x) and x > 0 for x in thresholds):
            raise ValueError('Nonempty camera set and positive timing limits required')
        self.cameras = tuple(cameras)
        self.camera_age_ns, self.state_age_ns, self.skew_ns, self.gap_ns = (
            int(x * 1e6) for x in thresholds)
        self.previous_ids = {}
        self.previous_cutoff = 0

    def robot(self, buffer, cutoff_ns):
        return self._robot(buffer.snapshot(cutoff_ns), cutoff_ns)

    def _robot(self, history, cutoff_ns):
        if not history.get('robot'):
            raise TimingError('Missing robot state at decision time')
        state = history['robot'][-1]
        if cutoff_ns - state.received_ns > self.state_age_ns:
            raise TimingError('Stale robot state')
        return state

    def select(self, buffer, cutoff_ns):
        if type(cutoff_ns) is not int or cutoff_ns <= self.previous_cutoff:
            raise TimingError('Decision times must be strictly increasing')
        history = buffer.snapshot(cutoff_ns)
        state = self._robot(history, cutoff_ns)
        selected, metadata = {}, {}
        for source in self.cameras:
            if not history.get(source):
                raise CameraTimingError(f'{source}: missing image', source=source)
            # Pick the newest image for which a measured state bracket exists.
            # Later images remain in history and may be selected next tick.
            candidates = [s for s in history[source] if s.received_ns <= state.received_ns]
            if not candidates:
                raise CameraTimingError(f'{source}: no causal state bracket', source=source)
            frame = candidates[-1]
            age = cutoff_ns - frame.received_ns
            if age > self.camera_age_ns:
                raise CameraTimingError(
                    f'{source}: stale image (age {age/1e6:.1f} ms, limit {self.camera_age_ns/1e6:g} ms)',
                    source=source, frame=frame.sequence, age_ms=age/1e6,
                    received_monotonic_ns=frame.received_ns,
                    acquisition_timing=frame.data.get('acquisition_timing'))
            selected[source] = frame
            metadata[source] = dict(**frame.metadata(), age_ms=age / 1e6,
                repeated=self.previous_ids.get(source) == frame.sequence,
                **bracket_state(history['robot'], frame.received_ns, self.gap_ns))
        stamps = [s.received_ns for s in selected.values()]
        skew = max(stamps) - min(stamps)
        if skew > self.skew_ns:
            raise CameraTimingError('Cross-camera receipt skew exceeds limit',
                                    skew_ms=skew/1e6, limit_ms=self.skew_ns/1e6)
        self.previous_ids = {key: value.sequence for key, value in selected.items()}
        self.previous_cutoff = cutoff_ns
        return state, selected, dict(decision_monotonic_ns=cutoff_ns,
            timing_basis='host_receipt_monotonic', exposure_synchronized=False,
            robot=dict(**state.metadata(), age_ms=(cutoff_ns-state.received_ns)/1e6),
            cameras=metadata, camera_receipt_skew_ms=skew/1e6)


class PeriodicClock:
    """Fixed-deadline clock; a missed deadline skips slots, never bursts commands."""

    def __init__(self, start_ns, hz=20):
        if hz != 20:
            raise ValueError('This acquisition contract is fixed at 20 Hz')
        self.period_ns = 50_000_000
        self.next_ns = start_ns

    def advance(self, now_ns):
        if now_ns < self.next_ns:
            raise TimingError('Tick called before its deadline')
        missed = (now_ns - self.next_ns) // self.period_ns
        lateness = now_ns - self.next_ns
        self.next_ns += (missed + 1) * self.period_ns
        return dict(lateness_ms=lateness / 1e6, skipped_slots=missed)
