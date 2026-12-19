"""Conservative edge-only idle trimming. No internal pauses or recordings are removed."""
import numpy as np


def propose_edges(actions, times, existing_start=0, min_wait_s=3., context_steps=20):
    actions, times = np.asarray(actions), np.asarray(times, dtype=np.int64)
    if len(actions) != len(times) or len(times) < 2 or np.any(np.diff(times) <= 0):
        raise ValueError('Invalid command timeline')
    active = np.flatnonzero(np.max(abs(actions), axis=1) > 1e-4)
    if not len(active):
        return existing_start, len(actions)
    first, last = int(active[0]), int(active[-1])
    start, stop = existing_start, len(actions)
    if (times[first]-times[0])/1e9 >= min_wait_s:
        start = max(start, min(first-context_steps, int(np.searchsorted(times,times[first]-1_000_000_000))-1))
    if (times[-1]-times[last])/1e9 >= min_wait_s:
        stop = min(stop, max(last+context_steps+1, int(np.searchsorted(times,times[last]+1_000_000_000,side='right'))))
    return max(0,start), stop


def static_state(rows):
    """Reject zero commands while robot feedback is still moving (single-arm contract)."""
    if not rows:
        return True
    states = np.stack([r['observations']['state'] for r in rows]).reshape(len(rows),-1)
    if states.shape[1] != 23 or not np.isfinite(states).all():
        return False
    span = np.ptp(states,axis=0)
    return bool(np.max(span[:7]) <= .002 and np.max(span[14:17]) <= .0002
                and np.max(span[17:23]) <= .002)
