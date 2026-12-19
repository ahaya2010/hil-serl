"""SpaceMouse recovery latch, independent of robot communication watchdogs."""

RECOVERY_WAIT_S = 8.0


class InputRecovery:
    def __init__(self, stale_s):
        self.stale_ns = round(stale_s * 1e9)
        self.started_ns = 0
        self.waiting = False

    def update(self, nonzero, motion_ns, now_ns, *, neutral_ns=0, started_ns=0):
        # A persisted event from HID/RT prevents an intervening fresh nonzero
        # packet from silently clearing a dropout observed by another process.
        trigger = started_ns
        if nonzero and now_ns - motion_ns > self.stale_ns:
            trigger = max(trigger, motion_ns + self.stale_ns)
        if motion_ns > now_ns or neutral_ns > now_ns or trigger > now_ns:
            raise RuntimeError('Future SpaceMouse timestamp')
        if trigger > self.started_ns and not self.waiting:
            self.started_ns, self.waiting = trigger, True
        if self.waiting:
            deadline = self.started_ns + round(RECOVERY_WAIT_S * 1e9)
            # Only an actual, fresh axis report at neutral can unlock motion.
            if now_ns >= deadline:
                raise RuntimeError('SpaceMouse recovery expired: no fresh neutral within 8 seconds')
            if self.started_ns < neutral_ns < deadline and 0 <= now_ns-neutral_ns <= self.stale_ns:
                self.waiting = False
        return dict(waiting=self.waiting, started_ns=self.started_ns)
