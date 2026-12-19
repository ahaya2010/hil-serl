"""Versioned preheld insertion/unplugging contract; validation opens no hardware."""

import hashlib
import json
from pathlib import Path

import gymnasium as gym
import numpy as np

from nubelax.policy_schema import transform

SCHEMA = 'preheld-hil-v1'
CAMERAS = ('wrist_1', 'wrist_2', 'side_policy')


def spaces():
    return gym.spaces.Box(-1, 1, (6,), np.float32), gym.spaces.Dict({
        'state': gym.spaces.Box(-np.inf, np.inf, (1, 19), np.float32),
        **{k: gym.spaces.Box(0, 255, (1, 128, 128, 3), np.uint8) for k in CAMERAS}})


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def file_digest(path):
    checksum = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            checksum.update(block)
    return checksum.hexdigest()


def load_config(path, *, live=False):
    path = Path(path).resolve()
    config = json.loads(path.read_text())
    validate_config(config, live=live)
    for key in ('limits_path', 'native_dir', 'output_dir'):
        if config.get(key):
            config[key] = str((path.parent / config[key]).resolve())
    if live:
        limits = json.loads(Path(config['limits_path']).read_text())
        if not limits.get('reviewed') or limits.get('EE_T_TCP') != config['EE_T_TCP']:
            raise ValueError('Reviewed insertion limits and acquisition TCP must match')
        if limits.get('translation_only', False):
            raise ValueError('Six-axis HIL requires translation_only=false')
        config['limits'] = limits
        source = Path(__file__).with_name('native_bridge.cpp')
        config['controller_source_sha256'] = file_digest(source)
    return config


def validate_config(c, *, live=False):
    if c.get('schema') != SCHEMA or c.get('task') not in ('insert', 'unplug'):
        raise ValueError('Need preheld-hil-v1 schema and task insert/unplug')
    if c.get('backend') not in ('synthetic', 'fr3'):
        raise ValueError('Implemented backends: synthetic, fr3; a Rokae driver must implement the backend contract')
    if c.get('policy_hz') != 20 or not 1 <= c.get('max_episode_seconds', 0) <= 120:
        raise ValueError('Use 20 Hz and a 1..120 second finite task horizon')
    if not isinstance(c.get('task_version'), str) or not c['task_version']:
        raise ValueError('task_version is required')
    if set(c.get('cameras', {})) != set(CAMERAS):
        raise ValueError('Both wrists and the global camera are required')
    if (any(type(c.get(key)) is not int for key in ('hold_button_index', 'stop_button_index'))
            or {c.get('hold_button_index'), c.get('stop_button_index')} != {0, 1}):
        raise ValueError('Mouse hold/stop indices must be distinct 0/1')
    if live:
        if c['backend'] != 'fr3' or c.get('calibration_status') != 'reviewed_insertion':
            raise ValueError('Live use requires FR3 and calibration_status=reviewed_insertion')
        transform(np.asarray(c['EE_T_TCP'], float).reshape(4, 4, order='F'))
        bias = np.asarray(c['wrench_bias_K'], float)
        if bias.shape != (6,) or not np.isfinite(bias).all():
            raise ValueError('Need six finite wrench bias values')
        serials = [c['cameras'][k].get('serial') for k in CAMERAS]
        if any(not s for s in serials) or len(set(map(str, serials))) != 3:
            raise ValueError('Provide three distinct camera serials')
        if [c['cameras'][k]['driver'] for k in CAMERAS] != ['realsense', 'realsense', 'zed']:
            raise ValueError('FR3 backend expects two RealSense wrists and one ZED global camera')
        for key in ('limits_path', 'native_dir', 'output_dir'):
            if not c.get(key):
                raise ValueError('Missing ' + key)
        g = c['gripper']
        for key in ('open_width_m', 'grasp_width_m', 'speed_m_s', 'force_n',
                    'epsilon_inner_m', 'epsilon_outer_m'):
            if not isinstance(g.get(key), (int, float)) or not np.isfinite(g[key]) or g[key] <= 0:
                raise ValueError('Gripper parameter missing/invalid: ' + key)
        if g['grasp_width_m'] >= g['open_width_m']:
            raise ValueError('Grasp width must be smaller than open width')


def contract(config):
    """Output paths, computer addresses and learning budgets do not define the task."""
    keys = ('schema', 'task', 'task_version', 'backend', 'policy_hz',
            'max_episode_seconds', 'cameras', 'rois', 'EE_T_TCP', 'wrench_bias_K',
            'gripper', 'calibration_id', 'limits')
    value = {k: config.get(k) for k in keys}
    if 'controller_source_sha256' in config:
        value['controller_source_sha256'] = config['controller_source_sha256']
    value['action_semantics'] = 'normalized_base_cartesian_input_to_backend; fixed_gripper'
    return value
