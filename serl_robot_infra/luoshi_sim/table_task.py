"""Fixed upright socket on a 0.72 m tabletop, with the right AR5 parked."""

import json
import xml.etree.ElementTree as ET

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .controller import DualController, pose, solve_ik
from .env import DualInsertionEnv
from .model import ASSETS, numbers, quat
from .scene import PLUG_LENGTH, build_scene, camera
from .gripper_model import TOOL_TCP
from .sensors import RIG, view_rotation

TASK = json.loads((ASSETS / 'table72_task.json').read_text())


def table_scene():
    root = ET.fromstring(build_scene())
    world = root.find('worldbody')
    table = world.find("geom[@name='table']")
    position = np.fromstring(table.get('pos'), sep=' ')
    half = np.fromstring(table.get('size'), sep=' ')
    position[2] = TASK['tabletop_height_m'] - half[2]
    table.set('pos', numbers(position))
    for geom in world.findall('geom'):
        if geom.get('type') == 'box' and geom.get('size') == '.035 .035 .35':
            p = np.fromstring(geom.get('pos'), sep=' ')
            p[2] = (TASK['tabletop_height_m'] - 2*half[2]) / 2
            geom.set('pos', numbers(p))
            geom.set('size', numbers([.035, .035, p[2]]))
    rotation = Rotation.from_euler('xyz', TASK['socket_rotation_rpy_deg'], degrees=True).as_matrix()
    fixture = ET.SubElement(world, 'body', name='table_socket_fixture',
        pos=numbers(TASK['socket_mouth_world_m']), quat=quat(rotation))
    right = root.find(".//body[@name='right_ag_cad']")
    for geom in list(right.findall('geom')):
        if geom.get('name', '').startswith('socket_'):
            right.remove(geom)
            p = np.fromstring(geom.get('pos'), sep=' ')
            p[2] -= TOOL_TCP
            geom.set('pos', numbers(p))
            fixture.append(geom)
    ET.SubElement(fixture, 'site', name='socket_mouth', size='.001', rgba='0 0 0 0')
    # Bottom plate supports the walls without filling the bore.
    ET.SubElement(world, 'geom', name='socket_fixture_plate', type='box',
                  pos=numbers([*TASK['socket_mouth_world_m'][:2], TASK['tabletop_height_m'] + .0015]),
                  size='.04 .035 .0015', rgba='.22 .45 .59 1')
    old = world.find("camera[@name='closeup']")
    world.remove(old)
    camera(world, 'closeup', [.22, .12, 1.04], TASK['socket_mouth_world_m'], 34)
    sensor = world.find("body[@name='scene_camera_body']")
    sensor.set('quat', quat(view_rotation(RIG['scene']['optical_position_world_m'],
                                         RIG['scene']['look_at_table_world_m'])))
    return ET.tostring(root, encoding='unicode')


class TableInsertionEnv(DualInsertionEnv):
    def __init__(self, images=True, max_steps=180):
        self.task_name = 'table72'
        self.xml = table_scene()
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.model)
        self.images, self.max_steps = images, max_steps
        self.renderers = {}
        self.observation_space = spaces.Dict(dict(state=spaces.Box(-np.inf, np.inf, (1, 105), np.float32),
            **{k: spaces.Box(0, 255, (1, 128, 128, 3), np.uint8) for k in self.image_keys if images}))
        self.action_space = spaces.Box(-1., 1., (12,), np.float32)
        self.nominal_q = []
        for side, pkey, rkey in [('left', 'left_initial_tcp_world_m', 'left_initial_rpy_deg')]:
            rotation = Rotation.from_euler('xyz', TASK[rkey], degrees=True).as_matrix()
            self.nominal_q.extend(solve_ik(self.model, side, np.array(TASK[pkey]), rotation))
        self.nominal_q.extend(TASK['right_park_q_rad'])
        self.nominal_q = np.asarray(self.nominal_q)
        mujoco.mj_forward(self.model, self.data)
        self.controller = DualController(self.model, self.data, workspace_low=[-.65, -.15, .735],
                                         workspace_high=[1.1, .7, 1.65])
        self.needs_reset = True

    def reset(self, *, seed=None, options=None):
        gym.Env.reset(self, seed=seed)
        spread = float((options or {}).get('spread', 1.))
        if not 0 <= spread <= 3:
            raise ValueError('Reset spread must be in [0, 3]')
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self.nominal_q
        p = np.array(TASK['left_initial_tcp_world_m']) + self.np_random.uniform(-1, 1, 3) * np.array(
            TASK['reset_translation_half_range_m']) * spread
        rotation = Rotation.from_euler('xyz', TASK['left_initial_rpy_deg'], degrees=True).as_matrix()
        rotation = Rotation.from_rotvec(self.np_random.uniform(-1, 1, 3) *
            TASK['reset_rotation_half_range_rad'] * spread).as_matrix() @ rotation
        self.data.qpos[:7] = solve_ik(self.model, 'left', p, rotation, self.nominal_q[:7])
        mujoco.mj_forward(self.model, self.data)
        self.controller.reset()
        self.steps, self.hold, self.needs_reset = 0, 0, False
        self.episode_contact_max = 0.
        self.previous_potential = self.potential(self.geometry())
        return self.observation(), self.info()

    def geometry(self):
        p, r = pose(self.data, 'left_tcp')
        sp, sr = pose(self.data, 'socket_mouth')
        return self.insertion_geometry(p, r, sp, sr)

    def step(self, action):
        action = np.asarray(action, float).copy()
        if action.shape != (12,) or not np.isfinite(action).all():
            raise ValueError('Action must be a finite 12-vector')
        action[6:] = 0.
        result = super().step(action)
        result[-1]['right_arm_action_masked'] = True
        return result

    def info(self):
        return dict(super().info(), domain='luoshi-ar5-table72-ag160-d405-zedmini-mujoco-v4', active_arm='left',
                    tabletop_height_m=TASK['tabletop_height_m'], socket_fixed=True)


class TableExpert:
    def __init__(self):
        self.inserting = False

    def action(self, env):
        p, r = pose(env.data, 'left_tcp')
        sp, sr = pose(env.data, 'socket_mouth')
        g = env.geometry()
        if g['lateral_m'] < .00018 and g['tilt_rad'] < .012:
            self.inserting = True
        if g['lateral_m'] > .001 or g['tilt_rad'] > .05:
            self.inserting = False
        depth = .014 if self.inserting else -.012
        target = sp + sr[:, 2] * (PLUG_LENGTH - depth)
        rotation = sr @ Rotation.from_euler('y', np.pi).as_matrix()
        action = np.zeros(12, np.float32)
        action[:3] = np.clip((target - p) / env.controller.translation_scale, -.5, .5)
        action[3:6] = np.clip(Rotation.from_matrix(rotation @ r.T).as_rotvec() /
                              env.controller.rotation_scale, -.5, .5)
        return action
