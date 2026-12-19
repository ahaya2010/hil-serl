"""Pure insertion geometry and simulation-time task state machine."""

import numpy as np
from nubelax.policy_schema import fixture_transform, transform_point


def insertion_geometry(tcp_position, tcp_rotation, config):
    frame = fixture_transform(config)
    tcp = transform_point(tcp_position, frame, inverse=True)
    axis = frame[:3, :3].T @ tcp_rotation[:, 2]
    tip = tcp + config['peg_length'] * axis
    depth, lateral = -tip[2], np.linalg.norm(tip[:2])
    tilt = np.arccos(np.clip(-axis[2], -1, 1))
    # Intersect the peg centreline with the slab occupied by the socket.
    shaft_clear = True
    if depth > 0:
        if axis[2] >= -1e-6:
            shaft_clear = False
        else:
            points = [tip[:2]]
            z = min(0., tcp[2])
            points.append((tip + axis * ((z - tip[2]) / axis[2]))[:2])
            effective_radius = config['peg_radius'] / abs(axis[2])
            shaft_clear = (max(np.linalg.norm(p) for p in points) + effective_radius
                           <= config['hole_radius'] + config['task']['penetration_tolerance_m'])
    return {'depth_m': float(depth), 'lateral_m': float(lateral), 'tilt_rad': float(tilt),
            'shaft_clear': bool(shaft_clear), 'tip_fixture': tip.tolist()}


class InsertionTask:
    def __init__(self, config):
        self.config = config
        self.hold_start = None
        self.stall_start = None
        self.stall_depth = None
        self.hold_elapsed = 0.

    def update(self, now, geometry, force, inward_speed, penetration=0.):
        c, g = self.config['task'], geometry
        if force > self.config['force_limit']:
            return 'force_limit'
        if (penetration < -c['penetration_tolerance_m'] or
                (g['depth_m'] > c['penetration_tolerance_m'] and not g['shaft_clear']) or
                g['depth_m'] > self.config['hole_depth']):
            return 'invalid_geometry'
        eligible = (g['depth_m'] >= c['success_depth_m'] and
                    g['lateral_m'] <= c['success_lateral_m'] and
                    g['tilt_rad'] <= c['success_tilt_rad'] and g['shaft_clear'] and
                    g.get('yaw_rad', 0.) <= c.get('success_yaw_rad', np.inf))
        if eligible:
            if self.hold_start is None:
                self.hold_start = now
            self.hold_elapsed = now - self.hold_start
            if self.hold_elapsed >= c['hold_s'] - 1e-9:
                return 'success'
        else:
            self.hold_start = None
            self.hold_elapsed = 0.
        if force > c['stall_force_N'] and inward_speed > 1e-5:
            if self.stall_start is None or g['depth_m'] - self.stall_depth >= c['stall_progress_m']:
                self.stall_start, self.stall_depth = now, g['depth_m']
            elif now - self.stall_start >= c['stall_window_s'] - 1e-9:
                return 'stagnation'
        else:
            self.stall_start = self.stall_depth = None
        return 'running'
