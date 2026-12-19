"""Versioned dual-arm policy contract, independent of SDKs and devices."""

import copy
import json
from pathlib import Path

import gymnasium as gym
import numpy as np

from nubelax.policy_schema import transform
from usb_insertion.hil_contract import digest, file_digest

SCHEMA = 'luoshi-dual-hil-v1'
ARMS = ('left', 'right')
CAMERAS = ('left_wrist', 'right_wrist', 'scene')
TASK_LAYOUTS = ('dual_preheld', 'table_fixed_left')
STATE_DIM = 105
ARM_FIELDS = {'q': [0, 7], 'dq': [7, 14], 'tcp_position': [14, 17],
              'tcp_rotation_columns': [17, 23], 'reference_position': [23, 26],
              'reference_rotation_columns': [26, 32], 'gripper_position': [32, 33],
              'gripper_valid': [33, 34], 'joint_reference': [34, 41],
              'reference_velocity': [41, 48]}


def finite(value, shape, name):
    result = np.asarray(value, dtype=np.float64)
    if result.shape != shape or not np.isfinite(result).all():
        raise ValueError(f'{name} requires finite shape {shape}')
    return result


def pose_features(pose):
    pose = transform(pose)
    return np.r_[pose[:3, 3], pose[:3, :2].T.reshape(-1)]


def pack_state(states, grippers, world_T_base):
    values, world_poses = [], []
    for arm in ARMS:
        state, gripper = states[arm], grippers[arm]
        q = finite(state['q'], (7,), arm + ' q')
        dq = finite(state['dq'], (7,), arm + ' dq')
        pose = transform(np.asarray(state['tcp_pose']))
        reference = transform(np.asarray(state['reference_pose']))
        position = float(gripper['position_normalized'])
        if not gripper.get('position_valid', True) or not np.isfinite(position) or not 0 <= position <= 1:
            raise ValueError('Measured gripper position required; no fabricated zero feedback')
        joint_reference = finite(state['joint_reference'], (7,), arm + ' joint reference')
        reference_velocity = finite(state['reference_velocity'], (7,), arm + ' reference velocity')
        values.append(np.r_[q, dq, pose_features(pose), pose_features(reference), position, 1.,
                            joint_reference, reference_velocity])
        world_poses.append(transform(np.asarray(world_T_base[arm])) @ pose)
    relative = np.linalg.inv(world_poses[0]) @ world_poses[1]
    return np.concatenate([*values, pose_features(relative)]).astype(np.float32)[None]


def spaces(config=None):
    return gym.spaces.Box(-1, 1, (12,), np.float32), gym.spaces.Dict({
        'state': gym.spaces.Box(-np.inf, np.inf, (1, STATE_DIM), np.float32),
        **{key: gym.spaces.Box(0, 255, (1, 128, 128, 3), np.uint8) for key in CAMERAS}})


def validate_config(c, *, live=False):
    if c.get('schema') != SCHEMA or c.get('backend') not in ('synthetic', 'ar5'):
        raise ValueError('Require luoshi-dual-hil-v1 and synthetic/ar5 backend')
    if c.get('task') not in ('insert', 'unplug') or not c.get('task_version'):
        raise ValueError('Explicit insert/unplug task and task_version required')
    if c.get('task_layout', 'dual_preheld') not in TASK_LAYOUTS:
        raise ValueError('Unknown task_layout')
    if c.get('task_layout') == 'table_fixed_left':
        height = c.get('table_top_z_m')
        if not isinstance(height, (int, float)) or not .2 <= height <= 1.5:
            raise ValueError('Table layout requires measured table_top_z_m in [0.2, 1.5]')
    if c.get('policy_hz') != 20 or not 1 <= c.get('max_episode_seconds', 0) <= 120:
        raise ValueError('Use 20 Hz and 1..120 second finite horizon')
    if c.get('gripper_mode') != 'fixed':
        raise ValueError('v1 supports preheld fixed grippers; in-episode gripper actions need a new schema')
    if set(c.get('cameras', {})) != set(CAMERAS) or set(c.get('world_T_base', {})) != set(ARMS):
        raise ValueError('Require three semantic cameras and both base transforms')
    for arm in ARMS:
        transform(np.asarray(c['world_T_base'][arm], float))
    if set(c.get('grippers', {})) != set(ARMS):
        raise ValueError('Configure both AG-160-95-W-S grippers')
    for g in c['grippers'].values():
        if g.get('model') != 'AG-160-95-W-S':
            raise ValueError('This installation uses AG-160-95-W-S; do not silently substitute another model')
    controls = c['teleop']
    if controls.get('mouse_count') not in (1, 2) or controls.get('initial_arm') not in ARMS:
        raise ValueError('Use one or two mice and an explicit initial arm')
    if {controls.get('hold_button_index'), controls.get('stop_button_index')} != {0, 1}:
        raise ValueError('Distinct hold/stop buttons required')
    for arm in ARMS:
        mapping = controls['mapping'][arm]
        indices = mapping['axes']
        if sorted(indices) != list(range(6)) or any(type(i) is not int for i in indices):
            raise ValueError('Mouse axis mapping must be a permutation of 0..5')
        signs = finite(mapping['signs'], (6,), 'axis signs')
        gain = finite(mapping['gain'], (6,), 'axis gain')
        if not np.isin(signs, [-1, 1]).all() or np.any(gain <= 0) or np.any(gain > 1):
            raise ValueError('Use +/-1 axis signs and gains in (0,1]')
        rotation = finite(mapping['base_R_input'], (3, 3), 'input rotation')
        frame = np.eye(4)
        frame[:3, :3] = rotation
        transform(frame)
    timing = c['timing']
    for key in ('state_age_ms', 'arm_skew_ms', 'camera_age_ms', 'camera_skew_ms', 'gripper_age_ms'):
        if not 0 < float(timing[key]) <= 500:
            raise ValueError('Invalid timing limit: ' + key)
    if not c.get('output_dir'):
        raise ValueError('output_dir required')
    if live:
        if c['backend'] != 'ar5' or c.get('calibration_status') != 'reviewed':
            raise ValueError('Live use requires AR5 and reviewed installation/TCP/workspace calibration')
        if not c.get('calibration_id') or not c.get('hardware_review_reference'):
            raise ValueError('Record installation review reference and calibration ID')
        devices = []
        for camera in c['cameras'].values():
            if camera.get('driver') not in ('realsense', 'zed') or not camera.get('serial'):
                raise ValueError('Live camera driver and serial required')
            devices.append(str(camera['serial']))
        if len(set(devices)) != len(devices):
            raise ValueError('Duplicate cameras')
        from .gripper import AG16095
        for g in c['grippers'].values():
            AG16095(g)  # Pure constructor validates exact-model protocol review; no I/O.
        if not c.get('driver'):
            raise ValueError('AR5 driver configuration required')
        from .arm_driver import validate_driver_config
        validate_driver_config(c['driver'], live=True)
        for arm in ARMS:
            if not np.array_equal(c['world_T_base'][arm], c['driver']['arms'][arm]['world_T_base']):
                raise ValueError('Observation and driver base calibration must match')


def load_config(path, *, live=False):
    path = Path(path).resolve()
    config = json.loads(path.read_text())
    config['output_dir'] = str((path.parent / config['output_dir']).resolve())
    config['controller_source_sha256'] = {name: file_digest(Path(__file__).with_name(name))
        for name in ('contract.py', 'controls.py', 'env.py', 'receipts.py', 'data.py',
                     'arm_driver.py', 'backend.py', 'gripper.py')}
    for name in ('sources.py', 'camera_calibration.py'):
        config['controller_source_sha256']['usb_insertion/' + name] = file_digest(
            Path(__file__).parent.parent / 'usb_insertion' / name)
    validate_config(config, live=live)
    return config


def contract(config):
    value = copy.deepcopy({key: config.get(key) for key in (
        'schema', 'backend', 'task', 'task_version', 'policy_hz', 'max_episode_seconds',
        'gripper_mode', 'cameras', 'rois', 'world_T_base', 'grippers', 'teleop',
        'driver', 'calibration_id', 'timing', 'controller_source_sha256')})
    def portable(v):
        if isinstance(v, dict):
            return {key: portable(item) for key, item in v.items()
                    if not key.endswith(('_env', '_path')) and key not in ('sdk_dir',)}
        if isinstance(v, list):
            return [portable(item) for item in v]
        return v
    value = portable(value)
    if config.get('task_layout', 'dual_preheld') != 'dual_preheld':
        value.update(task_layout=config['task_layout'], table_top_z_m=config['table_top_z_m'],
                     executed_action_mask=[1] * 6 + [0] * 6)
    value.update(action_semantics='left_then_right_normalized_base_cartesian_delta_fixed_gripper',
                 state_fields=ARM_FIELDS, state_dim=STATE_DIM,
                 state_layout='left48_right48_leftTCP_T_rightTCP9; rotations first two columns',
                 gripper_state='measured raw position / 1000; not physical gap or force')
    return value
