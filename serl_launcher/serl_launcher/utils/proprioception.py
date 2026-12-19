"""Train-only scaling: periodic FR3 angles and continuous AR5 rot6 states."""

import numpy as np


def periodic_features(state, xp=np):
    if state.shape[-1] != 19:
        raise ValueError('fr3-periodic-v1 requires the 19 dimensional FR3 state')
    return xp.concatenate((state[..., :3], xp.sin(state[..., 3:6]),
                           xp.cos(state[..., 3:6]), state[..., 6:]), axis=-1)


def fit_proprioception(states):
    features = periodic_features(np.asarray(states, np.float64)).reshape(-1, 22)
    if not len(features) or not np.isfinite(features).all():
        raise ValueError('Invalid training states')
    # Physical floors prevent near-constant dimensions amplifying sensor noise.
    floors = np.array([.001, .001, .01] + [.01]*6 + [.01]*3 + [.1]*3 +
                      [5.]*3 + [.1]*3 + [.01])
    return {'version': 'fr3-periodic-v1', 'mean': features.mean(0).tolist(),
            'scale': np.maximum(features.std(0), floors).tolist(),
            'fitted_frames': len(features)}


def proprioception_parameters(config):
    if config is None:
        return None, None
    if config['version'] not in ('fr3-periodic-v1', 'fr3-periodic-history-v1', 'luoshi-linear-105-v1', 'luoshi-cycle-70-v1', 'luoshi-cycle-goal-79-v1'):
        raise ValueError('Unknown proprioception transform')
    mean, scale = np.asarray(config['mean']), np.asarray(config['scale'])
    if config['version'] == 'luoshi-cycle-goal-79-v1':
        shape_ok = mean.shape == (79,)
    elif config['version'] == 'luoshi-cycle-70-v1':
        shape_ok = mean.shape == (70,)
    elif config['version'] == 'luoshi-linear-105-v1':
        shape_ok = mean.shape == (105,)
    else:
        shape_ok = mean.shape == (22,) if config['version'] == 'fr3-periodic-v1' else (mean.ndim == 2 and mean.shape[-1] == 22)
    if (not shape_ok or scale.shape != mean.shape or
            not np.isfinite(mean).all() or not np.isfinite(scale).all() or np.any(scale <= 0)):
        raise ValueError('Invalid proprioception statistics')
    if mean.ndim == 2:
        return tuple(map(tuple, mean.tolist())), tuple(map(tuple, scale.tolist()))
    return tuple(mean.tolist()), tuple(scale.tolist())


def scaled_features(state, mean, scale, xp=np):
    """Preserve FR3 periodic transform; AR5 already uses continuous rot6."""
    if state.shape[-1] == 70 and len(mean) == 79:
        features = cycle_goal_features(state, xp)
    elif state.shape[-1] in (70, 105) and len(mean) == state.shape[-1]:
        features = state
    else:
        features = periodic_features(state, xp)
    return (features - xp.asarray(mean)) / xp.asarray(scale)


def cycle_goal_features(state, xp=np):
    """Known-fixture goal conditioning, derived only from the recorded 70D state.

    Bound to the left-cycle v1 simulation mount (-0.04, 0, 1.30), Ry(-90).
    Adds position and continuous orientation error, never expert actions. The
    phase-dependent approach/withdraw offsets match the declared task geometry.
    This is a structured policy prior, not an uncalibrated vision-only policy.
    """
    base_r = xp.asarray([[0., 0., -1.], [0., 1., 0.], [1., 0., 0.]])
    position = xp.einsum('ij,...j->...i', base_r, state[..., 14:17]) + xp.asarray([-.04, 0., 1.30])
    columns = state[..., 17:23].reshape((*state.shape[:-1], 2, 3))
    rotation6 = xp.einsum('ij,...kj->...ki', base_r, columns).reshape((*state.shape[:-1], 6))
    axis = xp.cross(state[..., 60:63], state[..., 63:66])
    offset = .073*(1-state[..., 67]) + .014*state[..., 67]
    target = state[..., 57:60] + axis*offset[..., None]
    target = xp.where(state[..., 69:70] > .5, state[..., 48:51], target)
    orientation = xp.concatenate([-state[..., 60:63], state[..., 63:66]], axis=-1)
    orientation = xp.where(state[..., 69:70] > .5, state[..., 51:57], orientation)
    return xp.concatenate([state, target-position, orientation-rotation6], axis=-1)


def fit_luoshi_proprioception(states):
    values = np.asarray(states, np.float64).reshape(-1, 105)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError('Require finite 105D training observations')
    floors = np.tile([.01]*7 + [.02]*7 + [.001]*3 + [.01]*6 +
                     [.001]*3 + [.01]*6 + [.1]*2 + [.01]*7 + [.02]*7, 2)
    floors = np.r_[floors, [.001]*3, [.01]*6]
    return dict(version='luoshi-linear-105-v1', mean=values.mean(0).tolist(),
                scale=np.maximum(values.std(0), floors).tolist(), fitted_frames=len(values))


def fit_reward_proprioception(states, labels, position_scale=.0002):
    """Resolve submillimetre completion changes around training positive states."""
    if not np.isfinite(position_scale) or position_scale <= 0:
        raise ValueError('Position scale must be positive')
    positive = np.asarray(states)[np.asarray(labels, bool), -1]
    result = fit_proprioception(positive)
    features = periodic_features(positive.astype(np.float64))
    floors = np.array([position_scale]*3 + [.001]*6 + [.001]*3 + [.01]*3 + [2.]*3 + [.05]*3 + [.01])
    result['scale'] = np.maximum(features.std(0), floors).tolist()
    result['fit_source'] = 'positive current states in training split only; fine contact resolution'
    return result


def fit_reward_history(states, labels, position_scale=.00001):
    """Per-lag training statistics retain micrometre resolution at hold onset."""
    if not np.isfinite(position_scale) or position_scale <= 0:
        raise ValueError('Position scale must be positive')
    histories = np.asarray(states)[np.asarray(labels, bool)]
    if not len(histories) or not np.isfinite(histories).all():
        raise ValueError('Require finite positive training histories')
    features = periodic_features(histories.astype(np.float64))
    floors = np.array([position_scale]*3 + [.001]*6 + [.001]*3 + [.01]*3 + [2.]*3 + [.05]*3 + [.01])
    return {'version':'fr3-periodic-history-v1', 'mean':features.mean(0).tolist(),
            'scale':np.maximum(features.std(0),floors).tolist(), 'fitted_frames':len(histories),
            'fit_source':'positive histories from training episodes only, separately per lag'}
