"""Privileged geometric diagnostic controller, not a learned visual policy."""

import numpy as np
from scipy.spatial.transform import Rotation
from nubelax.policy_schema import ACTION_SCALE, fixture_transform, transform_point


def oracle_action(env):
    """Align and descend to 0.5 mm past the success threshold, at bounded speed."""
    p, r = env.physics.controller.pose()
    c = env.config
    frame = fixture_transform(c)
    target = transform_point([0, 0, c['peg_length'] - c['task']['success_depth_m'] - .0005], frame)
    target_rotation = frame[:3, :3] @ Rotation.from_euler('x', np.pi).as_matrix()
    error = Rotation.from_matrix(target_rotation @ r.T).as_rotvec()
    return np.r_[np.clip((target - p) / ACTION_SCALE[:3], -.3, .3),
                 np.clip(error / ACTION_SCALE[3:], -.2, .2)].astype(np.float32)
