"""Physical wrist/global mounting and policy views separate from display cameras."""

import json
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .model import ASSETS, numbers, quat

RIG = json.loads((ASSETS / 'sensor_rig.json').read_text())


def view_rotation(eye, target):
    z = np.asarray(eye, float) - np.asarray(target, float)
    z /= np.linalg.norm(z)
    up = np.array([0., 0., 1.]) if abs(z[2]) < .99 else np.array([0., 1., 0.])
    x = np.cross(up, z)
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z])


def add_sensor(root, parent, name, *, table=False):
    config = RIG[name]
    wrist = name != 'scene'
    eye = config['optical_position_parent_m' if wrist else 'optical_position_world_m']
    target = config['look_at_parent_m'] if wrist else config['look_at_table_world_m' if table else 'look_at_dual_world_m']
    rotation = view_rotation(eye, target)
    body = ET.SubElement(parent, 'body', name=name + '_camera_body', pos=numbers(eye), quat=quat(rotation))
    ET.SubElement(body, 'camera', name=name, fovy=str(config['fovy_deg']))
    assets = root.find('asset')
    meshname = 'd405_cad' if wrist else 'zedmini_cad'
    if assets.find(f"mesh[@name='{meshname}']") is None:
        ET.SubElement(assets, 'mesh', name=meshname,
            file=str(ASSETS / 'cache/peripherals' / ('realsense/d405.stl' if wrist else 'zed/zedm.stl')),
            scale='.001 .001 .001' if wrist else '1 1 1')
    # Manufacturer mesh frames: D405 front +z; ZED ROS camera body front +x.
    meshrot = Rotation.from_euler('y', np.pi).as_matrix() if wrist else np.array([[0,-1,0],[0,0,1],[-1,0,0]])
    meshpos = [.009, 0, .0038] if wrist else [.0315, 0, .022]
    ET.SubElement(body, 'geom', name=name + '_camera_visual', type='mesh', mesh=meshname,
                  pos=numbers(meshpos), quat=quat(meshrot), rgba='.52 .55 .58 1', mass='0',
                  contype='0', conaffinity='0', group='1')
    half = [.021, .021, .0115] if wrist else [.063, .014, .015]
    center = [.009, 0, .0153] if wrist else [.0315, 0, .016]
    # Compact collision envelope; inertia from a uniform housing, not CAD material calibration.
    ET.SubElement(body, 'geom', name=name + '_camera_collision', type='box',
                  pos=numbers(center), size=numbers(half), rgba='.3 .3 .3 0', group='3',
                  mass='.072' if wrist else '.063')
    back = np.asarray(eye) + rotation @ [0, 0, .025]
    if wrist:
        ET.SubElement(parent, 'geom', name=name + '_mount_bracket', type='capsule',
                      fromto=numbers([.035, -.03, .07, *back]), size='.004',
                      mass='.025', rgba='.15 .16 .18 1')
    else:
        for i, (start, end) in enumerate([([0, .025, 1.355], [0, .025, back[2]]),
                                          ([0, .025, back[2]], back)]):
            ET.SubElement(parent, 'geom', name=f'zed_mount_bracket_{i}', type='capsule',
                          fromto=numbers([*start, *end]), size='.006', rgba='.15 .16 .18 1')
    return body


def policy_rgb(env, name):
    width, height = RIG[name]['render_size']
    return cv2.resize(env.render(name, width, height), (128, 128), interpolation=cv2.INTER_AREA)
