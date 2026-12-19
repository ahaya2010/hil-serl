"""Build a reproducible scene from the unmodified, pinned FR3 source MJCF."""

from pathlib import Path
import copy
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
from nubelax.policy_schema import fixture_transform

ASSETS = Path(__file__).parent / 'assets'


def numbers(values):
    return ' '.join(f'{x:.10g}' for x in values)


def camera(parent, name, pos, target, fovy):
    # MuJoCo cameras look along local -Z, local +Y is up.
    z = np.asarray(pos) - target
    z /= np.linalg.norm(z)
    x = np.cross([0, 0, 1], z)
    if np.linalg.norm(x) < 1e-6:
        x = np.array([1., 0, 0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    ET.SubElement(parent, 'camera', name=name, pos=numbers(pos),
                  xyaxes=numbers(np.r_[x, y]), fovy=str(fovy))


def build_scene(config):
    c = config
    source = ASSETS / 'franka_fr3'
    root = ET.parse(source / 'fr3.xml').getroot()
    root.set('model', c['version'])
    root.find('compiler').set('meshdir', str((source / 'assets').resolve()))
    root.find('option').set('timestep', str(c['timestep']))
    root.find('option').set('iterations', '100')
    root.find('option').set('cone', 'elliptic')
    root.remove(root.find('keyframe'))
    root.remove(root.find('actuator'))
    actuator = ET.SubElement(root, 'actuator')
    for index, limit in enumerate(c['torque_limits'], 1):
        ET.SubElement(actuator, 'motor', name=f'torque{index}', joint=f'fr3_joint{index}',
                      gear='1', ctrllimited='true', ctrlrange=f'{-limit} {limit}')
    # Debug candidate friction is explicitly versioned; retain arm inertia/damping.
    for joint in root.findall('.//joint'):
        joint.set('frictionloss', str(c['joint_frictionloss']))
    world = root.find('worldbody')
    visual = ET.SubElement(root, 'visual')
    ET.SubElement(visual, 'global', offwidth='640', offheight='480')
    ET.SubElement(visual, 'headlight', diffuse='0.5 0.5 0.5', ambient='0.3 0.3 0.3')
    ET.SubElement(world, 'light', pos='0.3 -0.5 1.5', dir='0 0 -1', diffuse='0.7 0.7 0.7')
    ET.SubElement(world, 'geom', name='floor', type='plane', size='2 2 0.1', rgba='0.16 0.19 0.22 1')
    ET.SubElement(world, 'geom', name='table', type='box', pos='0.50 0 0.12',
                  size='0.20 0.30 0.025', rgba='0.45 0.38 0.30 1')
    frame = fixture_transform(c)
    q = Rotation.from_matrix(frame[:3, :3]).as_quat()
    fixture = ET.SubElement(world, 'body', name='hole_fixture',
                            pos=numbers(frame[:3, 3]), quat=numbers(q[[3, 0, 1, 2]]))
    center = np.zeros(3)
    # Tangential overlapping boxes form a convex polygon bore; no concave mesh.
    radius, thickness, n = c['hole_radius'], 0.012, c['wall_segments']
    tangent_half = (radius + 2 * thickness) * np.tan(np.pi / n) * 1.02
    for i in range(n):
        theta = 2 * np.pi * i / n
        pos = center + [(radius + thickness) * np.cos(theta),
                        (radius + thickness) * np.sin(theta), -c['hole_depth'] / 2]
        ET.SubElement(fixture, 'geom', name=f'hole_wall_{i}', type='box',
                      pos=numbers(pos), euler=f'0 0 {theta}',
                      size=numbers([thickness, tangent_half, c['hole_depth'] / 2]),
                      friction=numbers(c['friction']), solref=numbers(c['contact_solref']),
                      solimp=numbers(c['contact_solimp']), rgba='0.22 0.48 0.65 1')
    # Four feet support the socket outside the open bore; table remains below it.
    for x, y in [(1, 1), (1, -1), (-1, 1), (-1, -1)]:
        ET.SubElement(fixture, 'geom', name=f'socket_foot_{x}_{y}', type='box',
                      pos=numbers(center + [x * .019, y * .019, -.04]),
                      size='.006 .006 .01', rgba='.18 .30 .40 1')
    link7 = root.find(".//body[@name='fr3_link7']")
    tool = ET.SubElement(link7, 'body', name='preheld_tool', pos='0 0 .107')
    ET.SubElement(tool, 'geom', name='fixture', type='cylinder', pos='0 0 .02',
                  size='.014 .02', mass=str(c['fixture_mass']), rgba='.25 .28 .30 1')
    length = c['peg_length']
    ET.SubElement(tool, 'geom', name='peg', type='cylinder', pos=f'0 0 {0.04 + length / 2}',
                  size=numbers([c['peg_radius'], length / 2]), mass=str(c['peg_mass']),
                  friction=numbers(c['friction']), solref=numbers(c['contact_solref']), solimp=numbers(c['contact_solimp']),
                  rgba='.95 .62 .10 1')
    ET.SubElement(tool, 'site', name='tcp', pos='0 0 .04', size='.002')
    ET.SubElement(tool, 'site', name='peg_tip', pos=f'0 0 {0.04 + length}', size='.001')
    cameras = c.get('cameras', {
        'wrist_1': {'parent': 'tool', 'position': [.045, -.065, .01], 'target': [0, 0, .075], 'fovy_deg': 55},
        'wrist_2': {'parent': 'world', 'position': [1., -.85, .80], 'target': [.30, 0, .30], 'fovy_deg': 48},
    })
    for name, spec in cameras.items():
        camera(tool if spec['parent'] == 'tool' else world, name,
               np.array(spec['position'], dtype=float), np.array(spec['target']), spec['fovy_deg'])
    # Exclude the artificial rigid attachment's overlap with its mounting link.
    ET.SubElement(root.find('contact'), 'exclude', body1='fr3_link7', body2='preheld_tool')
    if c.get('connector') == 'usb-a-simplified':
        build_usb_connector(fixture, tool, c)
        for socket in c.get('additional_usb_sockets', []):
            other = copy.deepcopy(fixture)
            other.set('name', socket['name'])
            other.set('pos', numbers(socket['position']))
            q = np.asarray(socket['quaternion_xyzw'])
            other.set('quat', numbers(q[[3, 0, 1, 2]]))
            for geom in list(other.findall('geom')):
                name = geom.get('name')
                if name.startswith('socket_foot_'):
                    other.remove(geom)
                    continue
                geom.set('name', socket['name'] + '_' + name)
                if name.startswith('usb_mount_'):
                    geom.set('rgba', numbers(socket['mount_rgba']))
            world.append(other)
            support = socket.get('support')
            if support:
                ET.SubElement(world, 'geom', name=socket['name'] + '_support', type='box',
                              pos=numbers(support['position']), size=numbers(support['half_size']),
                              rgba=numbers(socket['mount_rgba']))
    return ET.tostring(root, encoding='unicode')


def build_usb_connector(fixture, tool, config):
    """Rectangular USB-like mechanical envelope, not an electrical connector model.

    Four convex socket walls leave a real open cavity. The plug is a solid
    collision envelope; no flexible cable, spring contacts or locking model.
    Dimensions are explicit simulation candidates, not a USB compliance claim.
    """
    for geom in list(fixture.findall('geom')):
        if geom.get('name', '').startswith('hole_wall_'):
            fixture.remove(geom)
    plug = tool.find("geom[@name='peg']")
    plug.set('type', 'box')
    plug.set('size', numbers([*config['usb_plug_half_xy'], config['peg_length']/2]))
    plug.set('rgba', '.72 .76 .82 1')
    mount = tool.find("geom[@name='fixture']")
    mount.set('type', 'box')
    mount.set('size', '.022 .018 .018')
    mount.set('rgba', '.12 .14 .18 1')
    for sign in (-1, 1):
        ET.SubElement(tool, 'geom', name=f'gripper_finger_{sign}', type='box',
                      pos=f'{sign * .011} 0 .033', size='.004 .007 .010',
                      mass='.025', rgba='.28 .30 .34 1')
    ET.SubElement(tool, 'geom', name='usb_boot', type='box', pos='0 0 .043',
                  size='.008 .005 .005', contype='0', conaffinity='0', mass='0', rgba='.12 .30 .65 1')
    # Visible dark recess and gold pads are visual-only annotations of the shell.
    for index, x in enumerate(np.linspace(-.004, .004, 4)):
        ET.SubElement(tool, 'geom', name=f'usb_pad_{index}', type='box',
                      pos=numbers([x, -.00227, .055]), size='.0006 .00003 .002',
                      contype='0', conaffinity='0', mass='0', rgba='.92 .67 .16 1')
    x, y = config['usb_socket_half_xy']
    depth = config['hole_depth']
    wall = .0008
    for name, pos, size in (
            ('left', [-x-wall, 0, -depth/2], [wall, y+2*wall, depth/2]),
            ('right', [x+wall, 0, -depth/2], [wall, y+2*wall, depth/2]),
            ('front', [0, -y-wall, -depth/2], [x, wall, depth/2]),
            ('back', [0, y+wall, -depth/2], [x, wall, depth/2])):
        ET.SubElement(fixture, 'geom', name=f'usb_socket_{name}', type='box',
                      pos=numbers(pos), size=numbers(size), rgba='.65 .70 .78 1',
                      friction=numbers(config['friction']), solref=numbers(config['contact_solref']),
                      solimp=numbers(config['contact_solimp']))
    # Dark mounting plate around the open socket, built from separate boxes.
    for name, pos, size in (
            ('left', [-.019, 0, -.018], [.009, .024, .012]),
            ('right', [.019, 0, -.018], [.009, .024, .012]),
            ('front', [0, -.017, -.018], [.010, .007, .012]),
            ('back', [0, .017, -.018], [.010, .007, .012])):
        ET.SubElement(fixture, 'geom', name=f'usb_mount_{name}', type='box',
                      pos=numbers(pos), size=numbers(size), rgba='.10 .25 .36 1')
