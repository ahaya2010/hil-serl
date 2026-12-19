"""Process-local Python housekeeping outside the active robot RT window."""

from contextlib import contextmanager
import gc
import sys


@contextmanager
def realtime_python():
    """Avoid cyclic-GC pauses and shorten Python thread handoff during RT.

    Reference counting stays enabled. Restore the caller's settings only after
    the robot loop has stopped. This is not an OS real-time scheduling guarantee.
    """
    was_enabled = gc.isenabled()
    interval = sys.getswitchinterval()
    gc.collect()
    gc.disable()
    sys.setswitchinterval(min(interval, .001))
    try:
        yield dict(cyclic_gc_during_rt=False, python_switch_interval_s=sys.getswitchinterval())
    finally:
        sys.setswitchinterval(interval)
        if was_enabled:
            gc.enable()

