"""Hardware-free HIL-SERL contract. Live motion is deliberately unavailable."""

import gymnasium as gym
import numpy as np

from nubelax.policy_schema import finite, pack_state, rotation_matrix

SCHEMA_ID = 'fr3-tabletop-pick-v1'
POLICY_IMAGE_KEYS = ('wrist_1', 'side_policy')
CLASSIFIER_IMAGE_KEYS = ('side_classifier',)
STATE_FIELDS = {'tcp_position_m': [0, 3], 'tcp_euler_xyz_rad': [3, 6],
                'tcp_velocity_base': [6, 12], 'tcp_force_base_n': [12, 15],
                'tcp_torque_base_nm': [15, 18], 'gripper_width_m': [18, 19],
                'target_position_tcp_m': [19, 22], 'target_valid': [22, 23]}


def pack_observation(position, rotation, velocity, wrench, gripper_width,
                     target_position_base, images):
    """Accept already transformed/measured state, never synthesize robot state."""
    proprio = pack_state(position, rotation, velocity, wrench, gripper_width)
    target = np.zeros((1, 4), np.float32)
    if target_position_base is not None:
        target[0, :3] = rotation_matrix(rotation).T @ (
            finite(target_position_base, (3,), 'target') - finite(position, (3,), 'TCP'))
        target[0, 3] = 1
    expected = set(POLICY_IMAGE_KEYS + CLASSIFIER_IMAGE_KEYS)
    if set(images) != expected:
        raise ValueError('All configured image keys are required')
    result = {'state': np.concatenate([proprio, target], axis=1)}
    for key, image in images.items():
        if image.shape != (1, 128, 128, 3) or image.dtype != np.uint8:
            raise ValueError(f'Invalid policy image {key}')
        result[key] = image.copy()
    return result


class TabletopPickEnv(gym.Env):
    """Spaces for BC/Learner initialization; not a simulator or a live backend."""

    def __init__(self, spec_only=True):
        if not spec_only:
            raise RuntimeError('Live tabletop control is not implemented/qualified. '
                               'Use scripts/fr3_tabletop_pick.py capture for read-only cameras.')
        self.schema_id = SCHEMA_ID
        self.action_space = gym.spaces.Box(-1, 1, (7,), np.float32)
        self.observation_space = gym.spaces.Dict({
            'state': gym.spaces.Box(-np.inf, np.inf, (1, 23), np.float32),
            **{key: gym.spaces.Box(0, 255, (1, 128, 128, 3), np.uint8)
               for key in POLICY_IMAGE_KEYS + CLASSIFIER_IMAGE_KEYS},
        })

    def reset(self, **kwargs):
        raise RuntimeError('Specification only: reset would require a qualified live backend')

    def step(self, action):
        raise RuntimeError('Specification only: no robot or gripper command is sent')

    def close(self):
        pass
