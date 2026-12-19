"""Frame conversion for a verified non-upright arm mounting configuration.

Inputs must come from the actual mounting configuration and installation
evidence. These transforms do not establish obstacle clearance or payload mass.
"""

import numpy as np
from scipy.spatial.transform import Rotation

from tabletop_pick.reference import pose_matrix


def world_rotation_base(orientation):
    angles = np.asarray([orientation[key] for key in ('roll', 'pitch', 'yaw')], float)
    if angles.shape != (3,) or not np.isfinite(angles).all():
        raise ValueError('Mounting roll/pitch/yaw must be finite radians')
    return Rotation.from_euler('xyz', angles).as_matrix()


def gravity_in_base(orientation):
    return world_rotation_base(orientation).T @ np.array([0., 0., -9.81])


def world_translation_waypoints(start_values, world_delta_m, orientation, step_m=.01):
    """Fixed EE attitude; at most 100 mm total and 20 mm per segment, no return."""
    start = pose_matrix(start_values)
    delta = np.asarray(world_delta_m, float)
    if delta.shape != (3,) or not np.isfinite(delta).all():
        raise ValueError('World displacement must be a finite XYZ vector')
    length = np.linalg.norm(delta)
    if not 0 < length <= .1000000001 or not np.isfinite(step_m) or not 0 < step_m <= .02:
        raise ValueError('World translation must be within 100 mm with steps up to 20 mm')
    delta_base = world_rotation_base(orientation).T @ delta
    count = int(np.ceil(length / step_m))
    waypoints = []
    for fraction in np.linspace(0, 1, count + 1)[1:]:
        target = start.copy()
        target[:3, 3] += fraction * delta_base
        waypoints.append({'kind': 'verified_mount_world_translation',
                          'world_offset_m': (fraction * delta).tolist(),
                          'target': target.flatten(order='F').tolist()})
    return waypoints
