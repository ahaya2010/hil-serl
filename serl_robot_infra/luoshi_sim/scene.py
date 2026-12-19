"""Official AR5/AG95 CAD, two wrist D405s and a fixed shoulder-mounted ZED Mini."""

import xml.etree.ElementTree as ET
import numpy as np

from .model import numbers, robot_xml
from .layout import LAYOUT
from .gripper_model import add_gripper, TOOL_TCP
from .sensors import add_sensor

PLUG_LENGTH = .028
PLUG_HALF = np.array([.006, .0025])
SOCKET_HALF = PLUG_HALF + .0008
SOCKET_DEPTH = .024


def camera(parent, name, eye, target, fovy=45):
    eye, target = np.array(eye), np.array(target)
    z = eye - target
    z /= np.linalg.norm(z)
    x = np.cross([0., 0., 1.], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    ET.SubElement(parent, 'camera', name=name, pos=numbers(eye),
                  xyaxes=numbers(np.r_[x, y]), fovy=str(fovy))


def build_scene():
    root, world, tips = robot_xml()
    ET.SubElement(world, 'light', pos='0 -.6 2.7', dir='0 .3 -1', diffuse='.8 .8 .8')
    ET.SubElement(world, 'light', pos='1 1 2.5', dir='-1 -1 -2', diffuse='.5 .5 .5')
    ET.SubElement(world, 'geom', name='floor', type='plane', size='3 3 .1', rgba='.14 .18 .23 1')
    table = LAYOUT['table']
    stand = LAYOUT['stand']
    height = LAYOUT['mounts']['left']['position_m'][2]
    column_height = height - stand['column_top_offset_m']
    ET.SubElement(world, 'geom', name='pedestal_column', type='cylinder',
                  pos=numbers([0, 0, column_height/2]), size=numbers([stand['column_radius_m'], column_height/2]),
                  rgba='.7 .73 .76 1')
    ET.SubElement(world, 'geom', name='pedestal_neck', type='cylinder',
                  pos=numbers([0, 0, height-.05]), size='.03 .04', rgba='.6 .63 .66 1')
    ET.SubElement(world, 'geom', name='pedestal_shoulder', type='box',
                  pos=numbers([0, 0, height]), size=numbers(stand['shoulder_half_size_m']),
                  rgba='.55 .58 .61 1')
    ET.SubElement(world, 'geom', name='pedestal_foot', type='cylinder',
                  pos='0 0 .025', size=numbers([stand['foot_radius_m'], .025]), rgba='.55 .58 .61 1')
    for angle in np.linspace(0, 2*np.pi, 4, endpoint=False):
        end = np.array([np.cos(angle), np.sin(angle), 0]) * .42
        ET.SubElement(world, 'geom', type='capsule', fromto=numbers([0, 0, .05, end[0], end[1], .05]),
                      size='.025', rgba='.7 .73 .76 1')
    ET.SubElement(world, 'geom', name='table', type='box', pos=numbers(table['position_m']),
                  size=numbers(table['half_size_m']),
                  rgba='.32 .38 .42 1')
    for x in (-.65, .65):
        for y in (.41, .91):
            ET.SubElement(world, 'geom', type='box', pos=numbers([x, y, .35]),
                          size='.035 .035 .35', rgba='.16 .19 .22 1')
    for side, flange in tips.items():
        tool = add_gripper(root, flange, side)
        add_sensor(root, tool, f'{side}_wrist')
        if side == 'left':
            ET.SubElement(tool, 'geom', name='plug', type='box',
                          pos=numbers([0, 0, TOOL_TCP + PLUG_LENGTH / 2]),
                          size=numbers([*PLUG_HALF, PLUG_LENGTH / 2]), rgba='.85 .72 .3 1')
            ET.SubElement(tool, 'site', name='plug_tip', pos=numbers([0, 0, TOOL_TCP + PLUG_LENGTH]),
                          size='.001', rgba='0 0 0 0')
        else:
            # Opening at TCP; four walls and back, open toward local +z.
            for axis in range(2):
                for sign in (-1, 1):
                    size = [SOCKET_HALF[0] + .003, SOCKET_HALF[1] + .003, SOCKET_DEPTH / 2]
                    size[axis] = .0015
                    pos = [0, 0, TOOL_TCP - SOCKET_DEPTH / 2]
                    pos[axis] = sign * (SOCKET_HALF[axis] + .0015)
                    ET.SubElement(tool, 'geom', name=f'socket_wall_{axis}_{sign}', type='box',
                                  pos=numbers(pos), size=numbers(size), rgba='.2 .48 .65 1')
            ET.SubElement(tool, 'geom', name='socket_back', type='box',
                          pos=numbers([0, 0, TOOL_TCP - SOCKET_DEPTH - .0015]),
                          size=numbers([*(SOCKET_HALF + .003), .0015]), rgba='.2 .48 .65 1')
    add_sensor(root, world, 'scene')
    camera(world, 'overview', [1.65, 2., 1.95], [0, .1, .95], 48)
    camera(world, 'mount_front', [0, 3., 1.55], [0, 0, 1.05], 48)
    camera(world, 'closeup', [.3, -.05, 1.36], [0, .35, 1.15], 32)
    return ET.tostring(root, encoding='unicode')
