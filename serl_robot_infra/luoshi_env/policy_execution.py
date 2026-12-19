"""Execution-only policy slowdown; replay retains the action actually sent."""

import numpy as np


def validate_scale(scale):
    scale = float(scale)
    if not np.isfinite(scale) or not 0 < scale <= 1:
        raise ValueError('Policy speed scale must be finite and in (0, 1]')
    return scale


def execution_action(proposed, scale):
    action = np.asarray(proposed, dtype=float)
    if not np.isfinite(action).all() or np.any(np.abs(action) > 1):
        raise ValueError('Policy action violates the normalized action contract')
    return action * validate_scale(scale)
