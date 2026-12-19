"""Bounded, passive HID timing evidence; never modifies controls or timestamps."""
from collections import deque


class MotionInputDiagnostics:
    def __init__(self, timeout_s, deadzone):
        self.timeout_ns = round(timeout_s * 1e9)
        self.deadzone = deadzone
        self.last_motion_ns = self.last_poll_ns = None
        self.nonzero = False
        self.expired = False
        self.reports = self.nonzero_reports = self.expirations = 0
        self.max_poll_gap_ns = self.max_nonzero_age_ns = 0
        self.events = deque(maxlen=10)

    def _check(self, now_ns):
        if self.last_motion_ns is None or not self.nonzero:
            return
        age = now_ns - self.last_motion_ns
        self.max_nonzero_age_ns = max(self.max_nonzero_age_ns, age)
        if age > self.timeout_ns and not self.expired:
            self.expirations += 1
            self.expired = True
            self.events.append(dict(observed_monotonic_ns=now_ns,
                                    last_motion_monotonic_ns=self.last_motion_ns,
                                    age_ms=age / 1e6))

    def motion(self, axes, now_ns):
        self._check(now_ns)
        self.reports += 1
        self.nonzero = any(abs(x) > self.deadzone for x in axes)
        self.nonzero_reports += int(self.nonzero)
        self.last_motion_ns = now_ns
        self.expired = False

    def poll(self, now_ns):
        if self.last_poll_ns is not None:
            self.max_poll_gap_ns = max(self.max_poll_gap_ns, now_ns-self.last_poll_ns)
        self.last_poll_ns = now_ns
        self._check(now_ns)

    def summary(self):
        return dict(motion_reports=self.reports, nonzero_reports=self.nonzero_reports,
                    nonzero_expiration_events=self.expirations,
                    max_poll_gap_ms=self.max_poll_gap_ns/1e6,
                    max_nonzero_sample_age_ms=self.max_nonzero_age_ns/1e6,
                    last_motion_monotonic_ns=self.last_motion_ns,
                    timeout_ms=self.timeout_ns/1e6, deadzone=self.deadzone,
                    recent_expirations=list(self.events))
