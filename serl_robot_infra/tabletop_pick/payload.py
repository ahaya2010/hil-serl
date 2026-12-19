"""Offline static gravity identification; never writes robot parameters.

Fit unmodelled mass and first moment separately from constant flange-frame
wrench offsets. This assumes an unchanged configuration, free-space stationary
samples, and rigid attachment. Cable pull and configuration-dependent model
errors can invalidate the fit. Static data cannot identify rotational inertia.
"""

import numpy as np

from tabletop_pick.reference import pose_matrix


def skew(vector):
    x, y, z = vector
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def flange_observation(state, gravity_base):
    """Return upward unit-mass support force and measured wrench at flange F."""
    gravity_base = np.asarray(gravity_base, float)
    if (gravity_base.shape != (3,) or not np.isfinite(gravity_base).all() or
            not 9.5 <= np.linalg.norm(gravity_base) <= 10.1):
        raise ValueError('Need a verified gravity vector in robot base coordinates')
    o_t_ee = pose_matrix(state['O_T_EE'])
    o_t_f = o_t_ee @ np.linalg.inv(pose_matrix(state['F_T_EE']))
    o_t_k = o_t_ee @ pose_matrix(state['EE_T_K'])
    wrench = np.asarray(state['K_F_ext_hat_K'], dtype=float)
    if wrench.shape != (6,) or not np.isfinite(wrench).all():
        raise ValueError('Invalid stiffness-frame wrench')
    force_o = o_t_k[:3, :3] @ wrench[:3]
    moment_f_o = (o_t_k[:3, :3] @ wrench[3:] +
                  np.cross(o_t_k[:3, 3] - o_t_f[:3, 3], force_o))
    r_f_o = o_t_f[:3, :3].T
    return -r_f_o @ gravity_base, np.r_[r_f_o @ force_o, r_f_o @ moment_f_o]


def summarize_static(rows, gravity_base):
    if len(rows) < 50:
        raise ValueError('At least 50 stationary samples required per pose')
    for state in rows:
        if state['has_errors'] or state['robot_mode'] != 1:
            raise ValueError('Static identification requires Idle without errors')
        dq = np.asarray(state['dq'], float)
        if dq.shape != (7,) or not np.isfinite(dq).all() or np.max(np.abs(dq)) > .01:
            raise ValueError('Moving samples cannot be used for static identification')
    q = np.asarray([state['q'] for state in rows])
    xyz = np.asarray([state['O_T_EE'][12:15] for state in rows])
    if (q.shape != (len(rows), 7) or not np.isfinite(q).all() or
            np.max(np.ptp(q, axis=0)) > .005 or
            np.linalg.norm(np.ptp(xyz, axis=0)) > .002):
        raise ValueError('Pose changed during static recording')
    samples = [flange_observation(state, gravity_base) for state in rows]
    gravity, wrench = map(np.asarray, zip(*samples))
    return {'samples': len(rows), 'support_gravity_F': gravity.mean(axis=0).tolist(),
            'wrench_F': wrench.mean(axis=0).tolist(),
            'wrench_std_F': wrench.std(axis=0).tolist()}


def _fit(gravity, wrench):
    force_a = np.vstack([np.column_stack([g, np.eye(3)]) for g in gravity])
    torque_a = np.vstack([np.column_stack([-skew(g), np.eye(3)]) for g in gravity])
    force_b, torque_b = wrench[:, :3].reshape(-1), wrench[:, 3:].reshape(-1)
    mass_bias, _, rank_f, _ = np.linalg.lstsq(force_a, force_b, rcond=None)
    moment_bias, _, rank_t, _ = np.linalg.lstsq(torque_a, torque_b, rcond=None)
    if rank_f < 4 or rank_t < 6:
        raise ValueError('Insufficient orientation excitation: gravity fit is rank deficient')
    return mass_bias, moment_bias, force_a, torque_a, force_b, torque_b


def fit_static_payload(observations):
    """Return a gated mass/COM candidate, explicitly excluding inertia/write approval."""
    if len(observations) < 6:
        raise ValueError('At least six independent static recordings required')
    gravity = np.asarray([row['support_gravity_F'] for row in observations], float)
    wrench = np.asarray([row['wrench_F'] for row in observations], float)
    if (gravity.shape != (len(observations), 3) or wrench.shape != (len(observations), 6)
            or not np.isfinite(gravity).all() or not np.isfinite(wrench).all()):
        raise ValueError('Invalid observations')
    mass_bias, moment_bias, a_f, a_t, b_f, b_t = _fit(gravity, wrench)
    mass, first_moment = float(mass_bias[0]), moment_bias[:3]
    residual_f = (a_f @ mass_bias - b_f).reshape(-1, 3)
    residual_t = (a_t @ moment_bias - b_t).reshape(-1, 3)
    conditions = [float(np.linalg.cond(a / np.linalg.norm(a, axis=0))) for a in (a_f, a_t)]
    com = first_moment / mass if abs(mass) > 1e-8 else None
    loo_masses, loo_coms, loo_force, loo_torque = [], [], [], []
    for index in range(len(gravity)):
        keep = np.arange(len(gravity)) != index
        try:
            mf, mt, *_ = _fit(gravity[keep], wrench[keep])
        except ValueError:
            continue
        loo_masses.append(float(mf[0]))
        if abs(mf[0]) > 1e-8:
            loo_coms.append(mt[:3] / mf[0])
        g = gravity[index]
        loo_force.append(float(np.linalg.norm(g * mf[0] + mf[1:] - wrench[index, :3])))
        loo_torque.append(float(np.linalg.norm(np.cross(mt[:3], g) + mt[3:] - wrench[index, 3:])))
    reasons = []
    if max(conditions) > 100:
        reasons.append('Orientation excitation is poorly conditioned')
    # Broad physical envelope, not a substitute for the actual parts measurement.
    if not .05 <= mass <= .35:
        reasons.append('Added mass is inconsistent with the D405 and light bracket envelope')
    if com is None or np.linalg.norm(com) > .30:
        reasons.append('Added center of mass is outside the provisional 0.30 m envelope')
    if len(loo_masses) != len(gravity) or len(loo_coms) != len(gravity):
        reasons.append('Held-out orientation fits are not all identifiable')
    if loo_masses and max(abs(m - mass) for m in loo_masses) > .025:
        reasons.append('Mass changes by more than 25 g when one pose is held out')
    if com is not None and loo_coms and max(np.linalg.norm(c - com) for c in loo_coms) > .02:
        reasons.append('Center of mass changes by more than 20 mm when one pose is held out')
    if loo_force and max(loo_force) > .5:
        reasons.append('Held-out force prediction error exceeds 0.5 N')
    if loo_torque and max(loo_torque) > .10:
        reasons.append('Held-out moment prediction error exceeds 0.10 Nm')
    return {'mass_com_candidate_qualified': not reasons, 'rejection_reasons': reasons,
            'added_mass_kg': mass, 'added_first_moment_F_kg_m': first_moment.tolist(),
            'added_com_F_m': com.tolist() if com is not None else None,
            'constant_force_bias_F_N': mass_bias[1:].tolist(),
            'constant_torque_bias_F_Nm': moment_bias[3:].tolist(),
            'scaled_condition_numbers': conditions,
            'force_residual_rms_N': float(np.sqrt(np.mean(residual_f**2))),
            'torque_residual_rms_Nm': float(np.sqrt(np.mean(residual_t**2))),
            'held_out_mass_kg': loo_masses,
            'held_out_force_error_N': loo_force, 'held_out_torque_error_Nm': loo_torque,
            'inertia_identified': False, 'parameter_write_ready': False,
            'note': 'Static candidate only; no parameter writes, no complete dynamic calibration.'}
