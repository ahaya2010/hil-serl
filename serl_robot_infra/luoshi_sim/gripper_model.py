"""Pinned manufacturer AG95 CAD at a fixed preheld articulation, with provenance."""

import json
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from .model import ASSETS, numbers, origin, quat

TOOL = json.loads((ASSETS / 'end_effector.json').read_text())
TOOL_TCP = TOOL['flange_to_tcp_m']


def add_gripper(root, flange, side):
    tree = ET.parse(ASSETS / 'cache/peripherals/ag95/model.urdf').getroot()
    links = {link.get('name'): link for link in tree.findall('link')}
    assets = root.find('asset')
    tool = ET.SubElement(flange, 'body', name=f'{side}_ag_cad')
    bodies = {'gripper_base_link': tool}
    # The standalone demo's ee orientation and 0.85 m pedestal are not tool CAD.
    for joint in tree.findall('joint'):
        parent = joint.find('parent').get('link')
        if parent not in bodies:
            continue
        child = joint.find('child').get('link')
        p, r = origin(joint)
        mimic = joint.find('mimic')
        angle = TOOL['finger_joint_rad']
        if mimic is not None:
            angle = angle * float(mimic.get('multiplier', 1)) + float(mimic.get('offset', 0))
        if joint.get('type') != 'fixed':
            axis = np.fromstring(joint.find('axis').get('xyz'), sep=' ')
            r = r @ Rotation.from_rotvec(axis * angle).as_matrix()
        bodies[child] = ET.SubElement(bodies[parent], 'body', name=f'{side}_{child}',
                                    pos=numbers(p), quat=quat(r))
    for name, body in bodies.items():
        link = links[name]
        inertial = link.find('inertial')
        ip, ir = origin(inertial)
        values = inertial.find('inertia').attrib
        inertia = np.array([[float(values['ixx']), float(values['ixy']), float(values['ixz'])],
                            [float(values['ixy']), float(values['iyy']), float(values['iyz'])],
                            [float(values['ixz']), float(values['iyz']), float(values['izz'])]])
        inertia = ir @ inertia @ ir.T
        ET.SubElement(body, 'inertial', mass=inertial.find('mass').get('value'), pos=numbers(ip),
                      fullinertia=numbers(inertia[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]))
        visual = link.find('visual')
        mesh = visual.find('geometry/mesh')
        filename = mesh.get('filename').rsplit('/', 1)[-1]
        mesh_name = 'ag95_' + filename.replace('.STL', '')
        if assets.find(f"mesh[@name='{mesh_name}']") is None:
            ET.SubElement(assets, 'mesh', name=mesh_name,
                          file=str(ASSETS / 'cache/peripherals/ag95' / filename), scale=mesh.get('scale'))
        vp, vr = origin(visual)
        for kind in ('visual', 'collision'):
            ET.SubElement(body, 'geom', name=f'{side}_{name}_{kind}', type='mesh', mesh=mesh_name,
                pos=numbers(vp), quat=quat(vr), mass='0', group='1' if kind == 'visual' else '3',
                contype='0' if kind == 'visual' else '1', conaffinity='0' if kind == 'visual' else '1',
                rgba=('.13 .15 .18 1' if name == 'gripper_base_link' else '.65 .68 .72 1')
                     if kind == 'visual' else '.4 .5 .6 0')
    ET.SubElement(tool, 'site', name=f'{side}_tcp', pos=numbers([0, 0, TOOL_TCP]), size='.002', rgba='0 0 0 0')
    return tool
