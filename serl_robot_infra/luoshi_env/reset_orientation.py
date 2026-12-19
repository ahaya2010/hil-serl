"""Taught base-frame TCP orientation for independent resets only."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .motion import matrix


def checked_rotation(value):
    rotation = np.asarray(value, dtype=float)
    if (rotation.shape != (3, 3) or not np.isfinite(rotation).all()
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-7)
            or not np.isclose(np.linalg.det(rotation), 1., atol=1e-7)):
        raise ValueError('Reset target must be a proper rotation matrix')
    return rotation


def load_target(path, arm):
    target = json.loads(Path(path).read_text())
    if target.get('schema') != 'luoshi-reset-orientation-v1' or target.get('arm') != arm:
        raise ValueError('Reset orientation schema/arm mismatch')
    checked_rotation(target['tcp_rotation_in_base'])
    matrix(target['flange_T_tcp'])
    return target


def check_robot(target, initial):
    if (target['robot_id_sha256'] != initial['robot_info']['id_sha256']
            or not np.allclose(target['flange_T_tcp'], initial['flange_T_tcp'], atol=1e-8)
            or not np.allclose(target['base_pose'], initial['base_pose'], atol=1e-8)):
        raise ValueError('Taught reset robot/tool/base changed; teach the orientation again')


def orientation_plan(robot, settings):
    target = settings['RESET_ORIENTATION_TARGET']
    start = matrix(robot['tcp'])
    if not np.allclose(robot['flange_T_tcp'], target['flange_T_tcp'], atol=1e-8):
        raise ValueError('Taught reset tool changed')
    goal = checked_rotation(target['tcp_rotation_in_base'])
    rotvec = Rotation.from_matrix(goal @ start[:3, :3].T).as_rotvec()
    angle = np.linalg.norm(rotvec)
    direction = rotvec / angle if angle > 1e-10 else np.zeros(3)
    if settings['CONTROL_FRAME'] == 'world':
        direction = np.asarray(robot['world_to_base']).T @ direction
    elif settings['CONTROL_FRAME'] == 'tool':
        direction = start[:3, :3].T @ direction
    speed = np.radians(settings['MAX_ANGULAR_SPEED_DEG_S'])
    if np.any(speed <= 0):
        raise ValueError('Reset rotation requires positive reference angular speeds')
    action = np.r_[np.zeros(3), direction * np.min(speed) / (speed * settings['ANGULAR_DIRECTION'])] * settings.get('RESET_SPEED_SCALE', 1.)
    return dict(kind='orientation', start_tcp=start.tolist(),
                flange_T_tcp=robot['flange_T_tcp'], goal_base=start[:3, 3].tolist(),
                goal_rotation=goal.tolist(), action=action.tolist())
