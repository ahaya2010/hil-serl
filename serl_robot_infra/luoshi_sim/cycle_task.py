"""Left preheld USB: side insertion, withdrawal and return to episode home.

Only the policy/expert supplies Cartesian actions. Phase transitions certify
measured progress; they never move joints or replace a policy action.
"""

import json
import xml.etree.ElementTree as ET

import cv2
import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .controller import DualController, pose, solve_ik
from .env import DualInsertionEnv, rot6
from .model import ASSETS, numbers, quat
from .scene import PLUG_LENGTH, camera
from .sensors import view_rotation
from .table_task import TASK, table_scene

CYCLE = json.loads((ASSETS / 'left_cycle.json').read_text())
PHASES = ('approach', 'insert', 'withdraw', 'return')


def cycle_scene():
    root = ET.fromstring(table_scene())
    world = root.find('worldbody')
    socket = root.find(".//body[@name='table_socket_fixture']")
    socket.set('pos', numbers(CYCLE['socket_mouth_world_m']))
    sr = Rotation.from_euler('xyz', CYCLE['socket_rotation_rpy_deg'], degrees=True).as_matrix()
    socket.set('quat', quat(sr))
    world.find("geom[@name='table']").set('rgba', '.8 .81 .79 1')
    # Dock body behind the port; separate face pieces leave the actual bore open.
    sp = np.array(CYCLE['socket_mouth_world_m'])
    center = sp - sr[:, 2] * .035
    center[2] = .723 + CYCLE['dock_height_m']/2
    ET.SubElement(world, 'geom', name='dock_body', type='box',
                  pos=numbers(center), size=numbers([.025, .009, CYCLE['dock_height_m']/2]), rgba='.07 .08 .08 1')
    plate = world.find("geom[@name='socket_fixture_plate']")
    plate.set('pos', numbers([center[0], center[1], .723]))
    plate.set('size', '.045 .035 .003')
    plate.set('rgba', '.3 .31 .32 1')
    # Remove nonexistent right wrist camera, including its mass and bracket.
    right = root.find(".//body[@name='right_ag_cad']")
    right.remove(right.find("body[@name='right_wrist_camera_body']"))
    right.remove(right.find("geom[@name='right_wrist_mount_bracket']"))
    left = root.find(".//body[@name='left_ag_cad']")
    left.remove(left.find("geom[@name='left_wrist_mount_bracket']"))
    hole = np.array(CYCLE['mount_hole_center_flange_m'])
    z = hole - np.array(CYCLE['camera_optical_target_flange_m'])
    z /= np.linalg.norm(z)
    x = np.cross([-1., 0., 0.], z); x /= np.linalg.norm(x)
    cr = np.column_stack([x, np.cross(z, x), z])
    # Rear mount plane to left optical origin; nominal housing dimensions.
    eye = hole - cr @ np.array([.009, 0., .023])
    body = left.find("body[@name='left_wrist_camera_body']")
    body.set('pos', numbers(eye)); body.set('quat', quat(cr))
    body.find('camera').set('fovy', str(np.degrees(2*np.arctan(240/CYCLE['d405_fy_480']))))
    ET.SubElement(left, 'site', name='d405_mount_hole_center', pos=numbers(hole), size='.002', rgba='1 .5 0 1')
    # Thin annular flange bracket represented by eight segments, not a solid
    # cylinder intersecting the gripper. Segment collision remains enabled.
    for i, a in enumerate(np.linspace(0, 2*np.pi, 8, endpoint=False)):
        b = a + np.pi/4
        p = [.047*np.cos(a), .047*np.sin(a), -.004]
        q = [.047*np.cos(b), .047*np.sin(b), -.004]
        ET.SubElement(left, 'geom', name=f'd405_base_ring_{i}', type='capsule',
                      fromto=numbers([*p, *q]), size='.003', rgba='.2 .2 .22 1', mass='.004')
    ET.SubElement(left, 'geom', name='d405_measured_bracket', type='capsule',
                  fromto=numbers([-.05, 0, 0, *hole]), size='.003', mass='.025', rgba='.2 .2 .22 1')
    scene = world.find("body[@name='scene_camera_body']")
    scene.set('pos', numbers(CYCLE['zed_eye_world_m']))
    scene.set('quat', quat(view_rotation(CYCLE['zed_eye_world_m'], [0, .48, .82])))
    scene.find('camera').set('fovy', str(np.degrees(2*np.arctan(360/CYCLE['zed_fy_720']))))
    for name, eye, target, fovy in [
            ('closeup', [.32, .19, 1.07], sp, 38),
            ('overview', [1.45, 1.65, 1.8], [0, .25, 1.03], 48)]:
        world.remove(world.find(f"camera[@name='{name}']"))
        camera(world, name, eye, target, fovy)
    return ET.tostring(root, encoding='unicode')


def ball(rng, radius):
    vector = rng.normal(size=3)
    return vector / np.linalg.norm(vector) * radius * rng.random()**(1/3)


class LeftCycleEnv(DualInsertionEnv):
    image_keys = ('left_wrist', 'scene')

    def __init__(self, images=True, max_steps=400):
        self.task_name = 'left_cycle'
        self.xml = cycle_scene()
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.model)
        self.images, self.max_steps, self.renderers = images, max_steps, {}
        self.observation_space = spaces.Dict(dict(state=spaces.Box(-np.inf, np.inf, (1, 70), np.float32),
            **{k: spaces.Box(0, 255, (1, 128, 128, 3), np.uint8) for k in self.image_keys if images}))
        self.action_space = spaces.Box(-1., 1., (12,), np.float32)
        mujoco.mj_forward(self.model, self.data)
        self.sp, self.sr = pose(self.data, 'socket_mouth')
        self.nominal_p = self.sp + np.array(CYCLE['home_offset_world_m'])
        self.nominal_r = self.sr @ Rotation.from_euler('y', np.pi).as_matrix()
        self.nominal_q = np.r_[solve_ik(self.model, 'left', self.nominal_p, self.nominal_r), TASK['right_park_q_rad']]
        self.data.qpos[:] = self.nominal_q
        mujoco.mj_forward(self.model, self.data)
        self.controller = DualController(self.model, self.data, workspace_low=[-.65, -.15, .755],
                                         workspace_high=[1.1, .8, 1.65])
        self.needs_reset = True

    def reset(self, *, seed=None, options=None):
        gym.Env.reset(self, seed=seed)
        spread = float((options or {}).get('spread', 1.))
        if not 0 <= spread <= 1.5:
            raise ValueError('Cycle spread must be in [0, 1.5]')
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self.nominal_q
        self.reset_rejections = []
        for attempt in range(64):
            self.offset = ball(self.np_random, CYCLE['translation_radius_m'] * spread)
            self.rot_offset = ball(self.np_random, CYCLE['rotation_radius_rad'] * spread)
            p = self.nominal_p + self.offset
            r = Rotation.from_rotvec(self.rot_offset).as_matrix() @ self.nominal_r
            try:
                self.data.qpos[:7] = solve_ik(self.model, 'left', p, r, self.nominal_q[:7])
            except ValueError:
                self.reset_rejections.append('unreachable')
                continue
            # The controller clips references 0.01 rad inside joint limits.
            # An IK pose outside that executable interval cannot be returned to.
            low, high = self.model.jnt_range[:7].T
            if np.any(self.data.qpos[:7] < low+.02) or np.any(self.data.qpos[:7] > high-.02):
                self.reset_rejections.append('controller_joint_margin')
                continue
            mujoco.mj_forward(self.model, self.data)
            if any(c.dist < -.0001 for c in self.data.contact):
                self.reset_rejections.append('initial_collision')
                continue
            break
        else:
            raise RuntimeError('No feasible reset in 64 draws; do not shrink the specified disturbance')
        self.home_p, self.home_r = pose(self.data, 'left_tcp')
        self.controller.reset()
        self.steps, self.hold, self.phase = 0, 0, 0
        self.inserted = self.withdrawn = self.needs_reset = False
        self.episode_contact_max = 0.
        self.events = []
        self.previous_potential = self.cycle_potential()
        return self.observation(), self.info()

    def geometry(self):
        p, r = pose(self.data, 'left_tcp')
        return self.insertion_geometry(p, r, self.sp, self.sr)

    def cycle_potential(self):
        p, r = pose(self.data, 'left_tcp')
        target, rotation = self.reference()
        return -10*np.linalg.norm(target-p) - .3*np.linalg.norm(Rotation.from_matrix(rotation@r.T).as_rotvec())

    def reference(self):
        if self.phase == 3:
            return self.home_p, self.home_r
        depth = .014 if self.phase == 1 else -.045
        return self.sp + self.sr[:, 2]*(PLUG_LENGTH-depth), self.nominal_r

    def step(self, action):
        # Reuse audited contact integration, but insertion is an intermediate
        # event. Its success cannot terminate the complete insertion cycle.
        old_phase = self.phase
        old_potential = self.cycle_potential()
        action = np.asarray(action, float).copy()
        if action.shape != (12,) or not np.isfinite(action).all():
            raise ValueError('Expected finite 12D archived action')
        action[6:] = 0
        images = self.images
        self.images = False
        try:
            _, _, _, _, info = super().step(action)
        finally:
            self.images = images
        self.needs_reset = False
        g = self.geometry()
        p, r = pose(self.data, 'left_tcp')
        if not info['failure']:
            if self.phase == 0 and g['lateral_m'] < .0005 and g['tilt_rad'] < .015 and abs(g['depth_m']+.045) < .002:
                self.phase = 1
            elif self.phase == 1 and info['success']:
                self.inserted = True
                self.phase = 2
            elif self.phase == 2 and g['depth_m'] < -.042:
                self.withdrawn = True
                self.phase = 3
        returned = (np.linalg.norm(p-self.home_p) < CYCLE['return_position_tolerance_m'] and
                    np.linalg.norm(Rotation.from_matrix(self.home_r@r.T).as_rotvec()) < CYCLE['return_rotation_tolerance_rad'])
        success = bool(self.inserted and self.withdrawn and self.phase == 3 and returned)
        if self.phase != old_phase:
            self.events.append(dict(step=self.steps, phase=PHASES[self.phase], geometry=g))
            self.hold = 0
        term = bool(success or info['failure'])
        trunc = bool(self.steps >= self.max_steps and not term)
        self.needs_reset = term or trunc
        # No shaping discontinuity when the task target changes.
        new_phase = self.phase
        self.phase = old_phase
        potential = self.cycle_potential()
        self.phase = new_phase
        reward = potential-old_potential-.001 + float(new_phase != old_phase) + 2*float(success)-float(bool(info['failure']))
        self.previous_potential = self.potential(g)
        info.update(self.info())
        info.update(success=success, terminated=term, truncated=trunc, bootstrap_mask=0. if term else 1.)
        return self.observation(), float(reward), term, trunc, info

    def observation(self):
        # 48 left-arm proprioception + 9 home pose + 9 calibrated fixed socket
        # pose + 4 task-phase bits. No scripted target action enters observation.
        images = self.images
        self.images = False
        state = super().observation()['state'][0, :48]
        self.images = images
        state = np.r_[state, self.home_p, rot6(self.home_r), self.sp, rot6(self.sr), np.eye(4)[self.phase]]
        obs = dict(state=state.astype(np.float32)[None])
        if images:
            for key, size in [('left_wrist', (256, 192)), ('scene', (320, 180))]:
                obs[key] = cv2.resize(self.render(key, *size), (128, 128), interpolation=cv2.INTER_AREA)[None]
        return obs

    def info(self):
        p, r = pose(self.data, 'left_tcp')
        return dict(domain='luoshi-left-usb-cycle-v1', task=self.task_name, geometry=self.geometry(),
                    sim_time_s=float(self.data.time), step=self.steps, phase=PHASES[self.phase],
                    inserted=self.inserted, withdrawn=self.withdrawn,
                    return_position_error_m=float(np.linalg.norm(p-self.home_p)),
                    return_rotation_error_rad=float(np.linalg.norm(Rotation.from_matrix(self.home_r@r.T).as_rotvec())),
                    initial_offset_m=self.offset.tolist(), initial_rotvec_rad=self.rot_offset.tolist(),
                    reset_rejections=list(self.reset_rejections),
                    episode_contact_max_n=self.episode_contact_max)


class CycleExpert:
    def action(self, env):
        p, r = pose(env.data, 'left_tcp')
        target, rotation = env.reference()
        action = np.zeros(12, np.float32)
        action[:3] = np.clip((target-p)/env.controller.translation_scale, -.7, .7)
        action[3:6] = np.clip(Rotation.from_matrix(rotation@r.T).as_rotvec()/env.controller.rotation_scale, -.7, .7)
        return action
