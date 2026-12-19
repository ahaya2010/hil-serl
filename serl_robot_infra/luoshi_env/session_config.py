"""Configuration and model contracts shared by single- and multi-arm sessions."""
import copy
import json
import os
from pathlib import Path

import numpy as np

from .cartesian_control import load_teleop_reference
from .episodes import SCHEMA
from .payload import read_reference, read_runtime_reference
from .images import camera_preprocess
from usb_insertion.image_settings import validate_image_settings

ROOT = Path(__file__).resolve().parents[2]


def load(path):
    config = json.loads(Path(path).read_text())
    if config.get('schema') != 'luoshi-session-v1':
        raise ValueError('Expected luoshi-session-v1 configuration')
    arms, cameras = config['arms'], config['cameras']
    order = config['arm_order']
    if not order or len(order) != len(set(order)) or set(order) != set(arms):
        raise ValueError('arm_order must contain each configured arm exactly once')
    if not cameras or any(not name.isidentifier() or name == 'state' for name in (*arms, *cameras)):
        raise ValueError('Device IDs must be identifiers; state is reserved')
    if set(arms).intersection(cameras):
        raise ValueError('Arm and camera IDs must be distinct')
    if config.get('policy_hz',20) != 20:
        raise ValueError('The current recording contract is 20 Hz')
    for spec in arms.values():
        if not all(isinstance(spec.get(k),str) and spec[k] for k in ('host_env','local_env')):
            raise ValueError('Arm addresses must use environment-variable names')
        if spec.get('gripper') and spec['gripper']['driver'] != 'xpanel_ag':
            raise ValueError('Unknown gripper adapter')
        if spec.get('payload_reference'):
            payload = spec['payload_reference']
            if not all(isinstance(payload.get(k),str) and payload[k] for k in ('path','prefix')):
                raise ValueError('payload_reference requires a source path and literal parameter prefix')
        if spec.get('runtime_payload_reference') and (
                not spec.get('payload_reference') or not isinstance(spec['runtime_payload_reference'], str)):
            raise ValueError('runtime_payload_reference requires a profile path and training payload reference')
    for spec in cameras.values():
        camera_preprocess(spec)
        validate_image_settings(spec.get('kind'), spec.get('image_settings'))
        if 'view_version' in spec and (not isinstance(spec['view_version'],str) or not spec['view_version'].strip()):
            raise ValueError('Camera view_version must be a nonempty string')
        if spec.get('kind') not in ('realsense','zed') or not spec.get('serial_env'):
            raise ValueError('Camera kind and serial_env required')
    if not config.get('task'):
        raise ValueError('Task name required')
    if 'success_reset' in config:
        reset = config['success_reset']
        if reset.get('kind') != 'withdraw_then_fixed' or len(arms) != 1:
            raise ValueError('success_reset requires single-arm withdraw_then_fixed')
        distance = float(reset.get('withdraw_distance_m', 0))
        if not np.isfinite(distance) or distance <= 0:
            raise ValueError('success_reset requires positive finite withdraw_distance_m')
        if not all(spec.get('manual_reset_pose_path') for spec in arms.values()):
            raise ValueError('success_reset requires a taught manual_reset_pose_path')
    if config.get('task_objective') not in (None, 'insertion_only'):
        raise ValueError('Unsupported explicit task_objective')
    if 'data_version' in config and (not isinstance(config['data_version'],str) or not config['data_version'].strip()):
        raise ValueError('data_version must be a nonempty string')
    if 'data_root_env' in config and (not isinstance(config['data_root_env'],str) or not config['data_root_env'].strip()):
        raise ValueError('data_root_env must name an environment variable')
    from .force_telemetry import configuration as force_configuration
    force_configuration(config, 'synthetic')
    return copy.deepcopy(config)


def validate_record_paths(config, backend, output, buffers):
    """Keep a new live batch out of directories left in old shell variables."""
    variable = config.get('data_root_env')
    if backend != 'live' or not variable:
        return
    value = os.environ.get(variable)
    if not value:
        raise ValueError('Set the new dataset directory in '+variable)
    root = Path(value).expanduser().resolve()
    for label, path in (('output',output),('buffers',buffers)):
        if path is not None and root not in Path(path).resolve().parents:
            raise ValueError(f'{label} must be inside {root}; refresh the current collection command, not old shell variables')


def deployment(config, backend):
    arms, cameras = {}, {}
    for name in config['arm_order']:
        spec = config['arms'][name]
        host, local = os.environ.get(spec['host_env']), os.environ.get(spec['local_env'])
        if backend != 'synthetic' and (not host or not local or host == local):
            raise ValueError('Set distinct robot/local addresses in '+spec['host_env']+' and '+spec['local_env'])
        reference = ROOT/config.get('teleop_reference','xcore/example/spacemouse_cartesian_rt.py')
        settings = load_teleop_reference(reference,host=host)
        arms[name] = dict(host=host,local=local,settings=settings,gripper=spec.get('gripper'))
        payload = spec.get('payload_reference')
        if payload:
            arms[name]['payload'] = read_reference(ROOT/payload['path'],payload['prefix'],
                                                   host=host if backend!='synthetic' else None)
            if spec.get('runtime_payload_reference'):
                arms[name]['payload_contract_load'] = arms[name]['payload']['load']
                arms[name]['payload'] = read_runtime_reference(ROOT/spec['runtime_payload_reference'],
                                                               name, arms[name]['payload'])
    hosts = [a['host'] for a in arms.values()]
    if backend != 'synthetic' and len(set(hosts)) != len(hosts):
        raise ValueError('Configured arms must address distinct controllers')
    for name, spec in config['cameras'].items():
        serial = 'synthetic-'+name if backend == 'synthetic' else os.environ.get(spec['serial_env'])
        if not serial:
            raise ValueError('Set camera serial in '+spec['serial_env'])
        cameras[name] = dict(spec,serial=str(serial))
    if len({c['serial'] for c in cameras.values()}) != len(cameras):
        raise ValueError('Duplicate configured camera serial')
    return arms,cameras


def contract(config, backend, arms, cameras):
    kinematics = {}
    for arm in config['arm_order']:
        settings = arms[arm]['settings']
        kinematics[arm] = {k:settings[k] for k in ('CONTROL_FRAME','MAX_LINEAR_SPEED_M_S',
            'MAX_ANGULAR_SPEED_DEG_S','LINEAR_DIRECTION','ANGULAR_DIRECTION','DEADZONE','FILTER_HZ','DT',
            'base_rpy_override_deg')}
    value = dict(schema=SCHEMA,task=config['task'],backend=backend,arm_order=list(config['arm_order']),
        action_shape=[6*len(arms)],state_shape=[1,23*len(arms)],
        action_semantics='normalized Cartesian velocity after continuous deadzone',
        state_order='per arm_order: q7,dq7,tcp_xyz3,tcp_rotation_first_two_columns6',
        policy_hz=20,kinematics=kinematics,
        images={name:dict(kind=c['kind'],serial=c['serial']) for name,c in cameras.items()},
        image_shape=[1,128,128,3],image_preprocess='resize full RGB; no rotation/crop',
        grippers={name:dict(driver=spec['gripper']['driver'],mode='fixed_during_episode',
                    feedback='episode_boundaries') for name,spec in arms.items() if spec['gripper']})
    for name, camera in cameras.items():
        preprocess = camera_preprocess(camera)
        if preprocess:
            value['images'][name]['preprocess'] = preprocess
        settings = validate_image_settings(camera['kind'], camera.get('image_settings'))
        if settings is not None:
            value['images'][name]['image_settings'] = settings
        if camera.get('view_version'):
            value['images'][name]['view_version'] = camera['view_version']
    if config.get('data_version'):
        value['data_version'] = config['data_version']
    if config.get('task_objective'):
        value['task_objective'] = config['task_objective']
    if any('preprocess' in image for image in value['images'].values()):
        value['image_preprocess'] = 'per-camera fixed ROI then INTER_AREA RGB resize; version 1'
    # Historical checkpoint/replay payload identity stays tied to its training
    # reference. Explicit deployment adaptations are persisted separately in
    # session.payload_reference and transition.infos.runtime_payloads.
    payloads = {name:spec.get('payload_contract_load', spec['payload']['load'])
                for name,spec in arms.items() if spec.get('payload')}
    if payloads:
        value['payloads'] = payloads
    # Persisted contracts and in-memory inference contracts must compare identically.
    return json.loads(json.dumps(value))


def spaces(task):
    import gymnasium as gym
    obs = dict(state=gym.spaces.Box(-np.inf,np.inf,tuple(task['state_shape']),np.float32))
    obs.update({name:gym.spaces.Box(0,255,tuple(task['image_shape']),np.uint8) for name in task['images']})
    return gym.spaces.Dict(obs), gym.spaces.Box(-1,1,tuple(task['action_shape']),np.float32)
