"""Pure numerical fr3-preheld-v1 contract; no simulator, network or devices."""

import gymnasium as gym
import numpy as np
from scipy.spatial.transform import Rotation

SCHEMA_ID = 'fr3-preheld-v1'
CAMERA_KEYS = ('wrist_1', 'wrist_2')
ACTION_SCALE = np.array([.002] * 3 + [.02] * 3)
POLICY_HZ = 20
STATE_FIELDS = {'pose': [0, 6], 'velocity': [6, 12], 'force': [12, 15],
                'torque': [15, 18], 'gripper': [18, 19]}


def finite(value, shape, name):
    value = np.asarray(value, dtype=np.float64)
    if value.shape != shape or not np.isfinite(value).all():
        raise ValueError(f'{name} must have shape {shape} and finite values')
    return value


def rotation_matrix(value):
    value = finite(value, (3, 3), 'rotation')
    if not np.allclose(value.T @ value, np.eye(3), atol=1e-7) or not np.isclose(np.linalg.det(value), 1, atol=1e-7):
        raise ValueError('Rotation must be proper orthonormal')
    return value


def quaternion_matrix(quaternion, order):
    q = finite(quaternion, (4,), 'quaternion')
    if order == 'wxyz':
        q = q[[1, 2, 3, 0]]
    elif order != 'xyzw':
        raise ValueError('Quaternion order must be explicit: xyzw or wxyz')
    if not np.isclose(np.linalg.norm(q), 1, atol=1e-6):
        raise ValueError('Quaternion must be normalized')
    return Rotation.from_quat(q).as_matrix()


def transform(value):
    value = finite(value, (4, 4), 'transform')
    rotation_matrix(value[:3, :3])
    if not np.allclose(value[3], [0, 0, 0, 1], atol=1e-9):
        raise ValueError('Invalid homogeneous transform')
    return value


def transform_point(point, base_T_frame, inverse=False):
    t = transform(base_T_frame)
    p = finite(point, (3,), 'point')
    return t[:3, :3].T @ (p - t[:3, 3]) if inverse else t[:3, :3] @ p + t[:3, 3]


def spaces():
    return (gym.spaces.Box(-1, 1, (6,), np.float32), gym.spaces.Dict({
        'state': gym.spaces.Box(-np.inf, np.inf, (1, 19), np.float32),
        **{k: gym.spaces.Box(0, 255, (1, 128, 128, 3), np.uint8) for k in CAMERA_KEYS},
    }))


def pack_state(position, rotation, velocity, wrench, gripper_width):
    p = finite(position, (3,), 'TCP position (m)')
    r = rotation_matrix(rotation)
    v = finite(velocity, (6,), 'TCP twist (m/s, rad/s)')
    w = finite(wrench, (6,), 'TCP wrench (N, Nm)')
    width = float(gripper_width)
    if not np.isfinite(width) or width < 0:
        raise ValueError('Gripper width must be finite nonnegative metres')
    state = np.empty(19, np.float32)
    state[0:3], state[3:6] = p, Rotation.from_matrix(r).as_euler('xyz')
    state[6:12], state[12:15], state[15:18], state[18] = v, w[:3], w[3:], width
    return state[None].copy()


def rgb_images(images, color_order):
    if color_order not in ('RGB', 'BGR') or set(images) != set(CAMERA_KEYS):
        raise ValueError('Explicit RGB/BGR and both canonical cameras are required')
    result = {}
    for key in CAMERA_KEYS:
        frame = np.asarray(images[key])
        if frame.shape != (128, 128, 3) or frame.dtype != np.uint8:
            raise ValueError(f'{key} must be uint8 128x128x3')
        result[key] = (frame if color_order == 'RGB' else frame[..., ::-1])[None].copy()
    return result


def pack_observation(position, rotation, velocity, wrench, gripper_width, images, color_order):
    return {'state': pack_state(position, rotation, velocity, wrench, gripper_width),
            **rgb_images(images, color_order)}


def shift_wrench(wrench_sensor, base_T_sensor, tcp_position):
    t = transform(base_T_sensor)
    wrench = finite(wrench_sensor, (6,), 'sensor wrench')
    force = t[:3, :3] @ wrench[:3]
    torque = t[:3, :3] @ wrench[3:] + np.cross(t[:3, 3] - finite(tcp_position, (3,), 'TCP'), force)
    return np.r_[force, torque]


def select_action(proposed, intervention=None, source='none'):
    action = finite(proposed, (6,), 'action')
    if intervention is None:
        if source != 'none':
            raise ValueError('Intervention source without an intervention')
    else:
        if source not in ('human', 'scripted'):
            raise ValueError('Explicit intervention source required')
        action = finite(intervention, (6,), 'intervention')
    return np.clip(action, -1, 1).copy()


class WorkspaceViolation(ValueError):
    pass


def accept_action(action, position, rotation, base_T_fixture, workspace_low, workspace_high,
                  action_scale=ACTION_SCALE):
    action = select_action(action)
    position = finite(position, (3,), 'position')
    rotation = rotation_matrix(rotation)
    scale = finite(action_scale, (6,), 'action scale')
    if np.any(scale <= 0):
        raise ValueError('Action scales must be positive')
    low, high = finite(workspace_low, (3,), 'workspace low'), finite(workspace_high, (3,), 'workspace high')
    if np.any(low >= high):
        raise ValueError('Empty workspace')
    frame = transform(base_T_fixture)
    local = frame[:3, :3].T @ (position - frame[:3, 3])
    if np.any(local < low - 1e-9) or np.any(local > high + 1e-9):
        raise WorkspaceViolation('Measured TCP is outside the workspace')
    # Clip the command ray, preserving base-axis direction and per-axis bounds
    # even when the workspace is rotated relative to the action frame.
    delta = frame[:3, :3].T @ (scale[:3] * action[:3])
    fraction = 1.
    for i in range(3):
        if delta[i] > 1e-15:
            fraction = min(fraction, (high[i] - local[i]) / delta[i])
        elif delta[i] < -1e-15:
            fraction = min(fraction, (low[i] - local[i]) / delta[i])
    executed = action.copy()
    executed[:3] *= np.clip(fraction, 0, 1)
    target = position + scale[:3] * executed[:3]
    target_rotation = Rotation.from_rotvec(scale[3:] * executed[3:]).as_matrix() @ rotation
    return executed.astype(np.float32), target, target_rotation


def fixture_transform(config):
    result = np.eye(4)
    result[:3, :3] = quaternion_matrix(config.get('fixture_quaternion_xyzw', [0, 0, 0, 1]), 'xyzw')
    result[:3, 3] = finite(config['hole_center'], (3,), 'hole center')
    return result


def transition_flags(terminated, truncated):
    return {'dones': bool(terminated or truncated), 'masks': float(not terminated)}


class SpecOnlyEnv(gym.Env):
    """Spaces only: no configuration files, model loads or external effects."""
    def __init__(self, backend):
        self.backend = backend
        self.schema_id = SCHEMA_ID
        self.action_space, self.observation_space = spaces()

    def reset(self, **kwargs):
        raise RuntimeError('spec_only exposes spaces; reset is disabled')

    def step(self, action):
        raise RuntimeError('spec_only exposes spaces; step is disabled')

    def close(self):
        pass
