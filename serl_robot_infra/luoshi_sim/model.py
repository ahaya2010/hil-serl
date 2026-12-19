"""Explicit URDF-to-MJCF conversion for the pinned official AR5 pair.

No xacro execution: only the concrete links/joints in this exact model are read.
Visual meshes are preserved. Collision meshes use MuJoCo convex hulls; the
insertion socket is built from separate boxes so its opening is not filled.
"""

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from .layout import BASES, BASE_ROTATIONS

ASSETS = Path(__file__).parent / 'assets'


def numbers(values):
    return ' '.join(f'{x:.12g}' for x in np.asarray(values).ravel())


def origin(node):
    o = node.find('origin')
    if o is None:
        return np.zeros(3), np.eye(3)
    return (np.fromstring(o.get('xyz', '0 0 0'), sep=' '),
            Rotation.from_euler('xyz', np.fromstring(o.get('rpy', '0 0 0'), sep=' ')).as_matrix())


def quat(matrix):
    return numbers(np.roll(Rotation.from_matrix(matrix).as_quat(), 1))


def source(side):
    return ET.parse(ASSETS / 'cache/rokae_description/urdf' /
                    f'AR5-5_07{side[0].upper()}-W4C4A2.urdf.xacro').getroot()


def urdf_fk(side, q):
    """Independent matrix-chain FK directly from the source URDF."""
    tree = source(side)
    transform = np.eye(4)
    transform[:3, :3] = BASE_ROTATIONS[side]
    transform[:3, 3] = BASES[side]
    index = 0
    for joint in tree.findall('joint'):
        p, r = origin(joint)
        step = np.eye(4)
        step[:3, :3], step[:3, 3] = r, p
        transform = transform @ step
        if joint.get('type') == 'revolute':
            axis = np.fromstring(joint.find('axis').get('xyz'), sep=' ')
            step = np.eye(4)
            step[:3, :3] = Rotation.from_rotvec(axis * q[index]).as_matrix()
            transform = transform @ step
            index += 1
    assert index == 7
    return transform


def add_arm(world, assets, actuators, contacts, side):
    tree = source(side)
    links = {link.get('name'): link for link in tree.findall('link')}
    base = ET.SubElement(world, 'body', name=f'{side}_mount', pos=numbers(BASES[side]),
                         quat=quat(BASE_ROTATIONS[side]))
    bodies = {'world': base}
    # Fixed mount and neighboring links are allowed to touch in the source CAD.
    chain = []
    index = 0
    for joint in tree.findall('joint'):
        child = joint.find('child').get('link')
        parent = joint.find('parent').get('link')
        p, r = origin(joint)
        label = child.rsplit('_', 1)[-1]
        body = ET.SubElement(bodies[parent], 'body', name=f'{side}_{label}',
                             pos=numbers(p), quat=quat(r))
        bodies[child] = body
        chain.append(f'{side}_{label}')
        if joint.get('type') == 'revolute':
            index += 1
            limit = joint.find('limit')
            name = f'{side}_joint{index}'
            ET.SubElement(body, 'joint', name=name, type='hinge',
                          axis=joint.find('axis').get('xyz'),
                          range=f"{limit.get('lower')} {limit.get('upper')}",
                          damping='1', armature='.02')
            effort = float(limit.get('effort'))
            ET.SubElement(actuators, 'motor', name=name, joint=name,
                          ctrllimited='true', ctrlrange=f'{-effort} {effort}')
        link = links[child]
        inertial = link.find('inertial')
        if inertial is not None and float(inertial.find('mass').get('value')) > 0:
            ip, ir = origin(inertial)
            values = inertial.find('inertia').attrib
            inertia = np.array([[float(values['ixx']), float(values['ixy']), float(values['ixz'])],
                                [float(values['ixy']), float(values['iyy']), float(values['iyz'])],
                                [float(values['ixz']), float(values['iyz']), float(values['izz'])]])
            inertia = ir @ inertia @ ir.T
            ET.SubElement(body, 'inertial', pos=numbers(ip), mass=inertial.find('mass').get('value'),
                          fullinertia=numbers(inertia[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]))
        for kind in ('visual', 'collision'):
            node = link.find(kind)
            if node is None:
                continue
            mesh = node.find('geometry/mesh')
            if mesh is None:
                raise ValueError('Unexpected geometry in pinned URDF')
            mesh_name = f'{side}_{label}_mesh'
            if kind == 'visual':
                path = ASSETS / 'cache' / mesh.get('filename').replace('package://', '')
                ET.SubElement(assets, 'mesh', name=mesh_name, file=str(path.resolve()),
                              scale=mesh.get('scale', '1 1 1'))
            gp, gr = origin(node)
            ET.SubElement(body, 'geom', name=f'{side}_{label}_{kind}', type='mesh', mesh=mesh_name,
                          pos=numbers(gp), quat=quat(gr), group='1' if kind == 'visual' else '3',
                          contype='0' if kind == 'visual' else '1',
                          conaffinity='0' if kind == 'visual' else '1',
                          rgba='.87 .89 .92 1' if kind == 'visual' else '.4 .5 .6 0', mass='0')
        if label == 'tcp':
            ET.SubElement(body, 'site', name=f'{side}_flange', size='.005', rgba='1 .5 0 1')
    # Hulls around compound wrist housings overlap across zero-length joints.
    # Exclude only up to two neighbors, not cross-arm or distant self collisions.
    for i, name in enumerate(chain):
        for other in chain[i + 1:i + 3]:
            ET.SubElement(contacts, 'exclude', body1=name, body2=other)
    return bodies[child]


def robot_xml():
    root = ET.Element('mujoco', model='AR5-W4C4A2-candidate-dual')
    ET.SubElement(root, 'compiler', angle='radian', autolimits='true', inertiafromgeom='auto')
    ET.SubElement(root, 'option', timestep='.002', integrator='implicitfast', cone='elliptic',
                  gravity='0 0 -9.81', iterations='60')
    default = ET.SubElement(root, 'default')
    ET.SubElement(default, 'geom', solref='.008 1', solimp='.95 .99 .001', friction='.6 .005 .0001')
    visual = ET.SubElement(root, 'visual')
    ET.SubElement(visual, 'global', offwidth='1280', offheight='960')
    ET.SubElement(visual, 'headlight', ambient='.3 .3 .3', diffuse='.6 .6 .6')
    assets = ET.SubElement(root, 'asset')
    world = ET.SubElement(root, 'worldbody')
    contacts = ET.SubElement(root, 'contact')
    actuators = ET.SubElement(root, 'actuator')
    tips = {side: add_arm(world, assets, actuators, contacts, side) for side in BASES}
    return root, world, tips
