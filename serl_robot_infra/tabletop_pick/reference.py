"""Offline waypoints for a visually reviewed return to one taught grasp pose.

These poses are not a collision-free planning certificate or an image servo.
Each segment is executed separately and checked against fresh hardware feedback.
"""

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def pose_matrix(values):
    pose = np.asarray(values, dtype=float).reshape(4, 4, order='F')
    rotation = pose[:3, :3]
    if (not np.isfinite(pose).all() or
            not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-7) or
            not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5) or
            abs(np.linalg.det(rotation) - 1) > 1e-5):
        raise ValueError('Invalid rigid pose')
    return pose


def return_waypoints(start_values, reference_values):
    start, reference = map(pose_matrix, (start_values, reference_values))
    if start[2, 3] < reference[2, 3] + .06:
        raise ValueError('Starting height must be at least 60 mm above taught grasp')
    if np.linalg.norm(start[:3, 3] - reference[:3, 3]) > .25:
        raise ValueError('Reference is outside this bounded return procedure')
    rotations = Rotation.from_matrix(np.stack([start[:3, :3], reference[:3, :3]]))
    angle = (rotations[0].inv() * rotations[1]).magnitude()
    if angle > np.deg2rad(20):
        raise ValueError('Orientation difference exceeds reviewed local procedure')
    result = []
    current = start.copy()

    def append(kind, pose):
        result.append({'kind': kind, 'target': pose.flatten(order='F').tolist()})

    count = max(1, int(np.ceil(angle / np.deg2rad(4))))
    for fraction in np.linspace(0, 1, count + 1)[1:]:
        current[:3, :3] = Slerp([0, 1], rotations)(fraction).as_matrix()
        append('align_orientation_above_platform', current)
    lateral_start = current[:3, 3].copy()
    lateral_end = reference[:3, 3].copy()
    lateral_end[2] = start[2, 3]
    count = max(1, int(np.ceil(np.linalg.norm(lateral_end - lateral_start) / .02)))
    for fraction in np.linspace(0, 1, count + 1)[1:]:
        current[:3, 3] = lateral_start + fraction * (lateral_end - lateral_start)
        append('translate_above_grasp', current)
    # Keep a 3 mm upward offset for the first grasp approach because measured
    # Cartesian impedance tracking differs from the requested position.
    final_z = reference[2, 3] + .003
    while current[2, 3] - final_z > 1e-9:
        distance = current[2, 3] - reference[2, 3]
        current[2, 3] = max(final_z, current[2, 3] - (.01 if distance > .025 else .005))
        append('approach_grasp_from_above', current)
    return result


def upward_test_waypoints(start_values, distance_m=.05):
    """Fixed orientation, base +Z only, at most 50 mm total and 10 mm per step."""
    if not np.isfinite(distance_m) or not 0 < distance_m <= .05:
        raise ValueError('Upward test distance must be in (0, 0.05] metres')
    start = pose_matrix(start_values)
    count = int(np.ceil(distance_m / .01))
    points = []
    for offset in np.linspace(0, distance_m, count + 1)[1:]:
        target = start.copy()
        target[2, 3] += offset
        points.append({'kind': 'fixed_orientation_base_z_test',
                       'target': target.flatten(order='F').tolist()})
    return points


def segment_fields(state, target_values, minimum_z):
    if not np.isfinite(minimum_z):
        raise ValueError('Minimum height must be finite')
    if not state['ok'] or state['has_errors'] or state['robot_mode'] != 1:
        raise ValueError('Arm must be Idle without errors; no recovery is performed')
    start, target = map(pose_matrix, (state['O_T_EE'], target_values))
    q = np.asarray(state['q'], float)
    dq = np.asarray(state['dq'], float)
    if q.shape != (7,) or dq.shape != (7,) or not np.isfinite(q).all() or not np.isfinite(dq).all():
        raise ValueError('Invalid joint feedback')
    if np.max(np.abs(dq)) > .01:
        raise ValueError('Arm must be stationary')
    distance = np.linalg.norm(start[:3, 3] - target[:3, 3])
    angle = (Rotation.from_matrix(start[:3, :3]).inv() * Rotation.from_matrix(target[:3, :3])).magnitude()
    if distance > .025 or angle > np.deg2rad(5):
        raise ValueError('Segment exceeds 25 mm / 5 degrees')
    low = np.minimum(start[:3, 3], target[:3, 3]) - .004
    high = np.maximum(start[:3, 3], target[:3, 3]) + .004
    low[2] = max(low[2], minimum_z)
    if np.any(start[:3, 3] < low) or np.any(target[:3, 3] < low):
        raise ValueError('Pose violates taught minimum height')
    # Extra margin covers the measured-vs-commanded start difference checked by C++.
    duration = max(4., 1.875 * (distance + .002) / .004, 1.875 * (angle + .01) / .018)
    return dict(start=state['O_T_EE'], target=target_values, tool=state['F_T_EE'],
                low=low.tolist(), high=high.tolist(), joint_low=(q - .12).tolist(), joint_high=(q + .12).tolist(),
                mass_ee=state['m_ee_kg'], mass_load=state['m_load_kg'],
                center_ee=state['F_x_Cee'], center_load=state['F_x_Cload'],
                inertia_ee=state['I_ee'], inertia_load=state['I_load'], duration=duration,
                speed=.005, omega=.02, force=8, torque=3, position_error=.003,
                rotation_error=.02, joint_speed=.08, success_rate=.995, period=.002,
                cpu=6, reviewed=1)


def write_segment(path, fields):
    text = 'FR3_BOTTLE_EMPTY_SEGMENT_V1\n'
    for name, value in fields.items():
        values = value if isinstance(value, list) else [value]
        text += name + ' ' + ' '.join(format(v, '.17g') for v in values) + '\n'
    path.write_text(text)


def completion_check(before, after, target_values):
    """A successful control return alone is insufficient to advance a path."""
    arm, gripper = after['arm'], after['gripper']
    problems = []
    if not arm['ok'] or arm['has_errors'] or arm['robot_mode'] != 1:
        problems.append('Robot is not Idle without errors')
    if not gripper['ok'] or gripper['is_grasped']:
        problems.append('Empty gripper state is not confirmed')
    actual, target = map(pose_matrix, (arm['O_T_EE'], target_values))
    position_error = float(np.linalg.norm(actual[:3, 3] - target[:3, 3]))
    angle = float((Rotation.from_matrix(actual[:3, :3]).inv() *
                   Rotation.from_matrix(target[:3, :3])).magnitude())
    if position_error > .003 or angle > .02:
        problems.append('Measured final pose exceeds target tolerance')
    dq = np.asarray(arm['dq'], float)
    if dq.shape != (7,) or not np.isfinite(dq).all() or np.max(np.abs(dq)) > .01:
        problems.append('Stationary joint state is not confirmed')
    for field in ('F_T_EE', 'F_x_Cee', 'F_x_Cload', 'I_ee', 'I_load', 'm_ee_kg', 'm_load_kg'):
        if not np.allclose(before['arm'][field], arm[field], rtol=0, atol=1e-6):
            problems.append(f'Tool/payload changed: {field}')
    width = gripper['width_m']
    if not np.isfinite(width) or abs(width - before['gripper']['width_m']) > .001:
        problems.append('Gripper width changed during empty-hand movement')
    return {'ok': not problems, 'problems': problems,
            'position_error_m': position_error, 'rotation_error_rad': angle}
