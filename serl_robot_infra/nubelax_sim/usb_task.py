"""Rectangular preheld USB task geometry, separate from the frozen peg task."""

from itertools import product
from pathlib import Path

import numpy as np

from nubelax.policy_schema import fixture_transform, transform_point
from .insertion_env import NubelaXSimEnv


SIGNS = np.array(list(product((-1, 1), repeat=3)))
EDGES = np.array([(i, j) for i in range(8) for j in range(i + 1, 8)
                  if np.count_nonzero(SIGNS[i] != SIGNS[j]) == 1])
DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / 'configs/sim_usb_insertion.json'


def usb_geometry(tcp_position, tcp_rotation, config):
    """Clip the actual rectangular plug against the socket's depth slab.

    A cylindrical radius check would wrongly accept a USB plug rotated 90 deg.
    Geometry is an evaluation/reward oracle, never a policy observation.
    """
    frame = fixture_transform(config)
    position = transform_point(tcp_position, frame, inverse=True)
    rotation = frame[:3, :3].T @ tcp_rotation
    length = config['peg_length']
    tip = position + length * rotation[:, 2]
    half = np.array([*config['usb_plug_half_xy'], length / 2])
    corners = (SIGNS * half + [0, 0, length / 2]) @ rotation.T + position
    bottom = -config['hole_depth']
    points = [corners[(corners[:, 2] >= bottom) & (corners[:, 2] <= 0)]]
    a, b = corners[EDGES[:, 0]], corners[EDGES[:, 1]]
    dz = b[:, 2] - a[:, 2]
    for plane in (bottom, 0.):
        crosses = (np.abs(dz) > 1e-12) & ((a[:, 2] - plane) * (b[:, 2] - plane) <= 0)
        fraction = (plane - a[crosses, 2]) / dz[crosses]
        points.append(a[crosses] + fraction[:, None] * (b[crosses] - a[crosses]))
    section = np.concatenate(points)
    tolerance = config['task']['penetration_tolerance_m']
    shaft_clear = bool(np.all(np.abs(section[:, :2]) <=
                             np.array(config['usb_socket_half_xy']) + tolerance))
    return dict(depth_m=float(-tip[2]), lateral_m=float(np.linalg.norm(tip[:2])),
                tilt_rad=float(np.arccos(np.clip(-rotation[2, 2], -1, 1))),
                yaw_rad=float(abs(np.arctan2(rotation[1, 0], rotation[0, 0]))),
                shaft_clear=shaft_clear, tip_fixture=tip.tolist())


class USBInsertionEnv(NubelaXSimEnv):
    """Default RGB/state/action contract, with rectangular USB success semantics."""

    def __init__(self, config_path=None, **kwargs):
        super().__init__(config_path or DEFAULT_CONFIG, **kwargs)
        if not self.spec_only:
            if self.config.get('connector') != 'usb-a-simplified':
                self.close()
                raise ValueError('USB task requires a rectangular USB scene')
            self.nominal_center = np.array(self.config['hole_center'])

    def reset(self, *, seed=None, options=None):
        if self.spec_only:
            return super().reset(seed=seed, options=options)
        seed = int(seed) if seed is not None else int(np.random.default_rng().integers(2**31))
        rng = np.random.default_rng(np.random.SeedSequence([seed, 871]))
        options = dict(options or {})
        span = self.config['task'].get('socket_xy_m', 0.)
        offset = np.asarray(options.pop('socket_offset', [*rng.uniform(-span, span, 2), 0.]))
        if offset.shape != (3,) or not np.isfinite(offset).all() or np.any(np.abs(offset) > .01):
            raise ValueError('Socket offset must be a finite 3-vector within 1 cm')
        center = self.nominal_center + offset
        self.physics.substep_callback = self._substep
        self.config['hole_center'] = center.tolist()
        self.physics.config['hole_center'] = center.tolist()
        self.physics.model.body('hole_fixture').pos[:] = center
        # Robot start is independent of the socket position. Only RGB can reveal
        # the episode's socket offset; the 19-dim state contains robot sensors.
        if 'tip_offset' not in options:
            jitter = self.config['task']['reset_xy_m']
            options['tip_offset'] = (np.r_[rng.uniform(-jitter, jitter, 2), 0.] - offset).tolist()
        obs, info = super().reset(seed=seed, options=options)
        self.randomization['socket_offset'] = offset.tolist()
        info['randomization'] = self.randomization.copy()
        return obs, info

    def geometry(self):
        position, rotation = self.physics.controller.pose()
        return usb_geometry(position, rotation, self.config)

    def begin_withdrawal(self):
        """Permit physical retraction after success, without resetting joint state.

        This is a demonstration phase, excluded from insertion training/reward.
        The physics environment still checks force, workspace and joint limits.
        """
        if self.task.hold_elapsed < self.config['task']['hold_s'] - 1e-9 or not self._needs_reset:
            raise RuntimeError('Withdrawal requires a completed successful insertion')
        self.physics.substep_callback = None
        self.physics._needs_reset = False
        self.physics.steps = 0
