"""Fast 20 Hz dual-arm insertion simulation; never connects to hardware."""

import hashlib
import json
from pathlib import Path

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from . import DOMAIN
from .controller import DualController, pose, solve_ik
from .model import ASSETS, BASES, BASE_ROTATIONS
from .layout import LAYOUT, LAYOUT_PATH, TASK_CENTER
from .scene import PLUG_LENGTH, PLUG_HALF, SOCKET_HALF, SOCKET_DEPTH, build_scene
from .sensors import policy_rgb
from .gripper_model import TOOL


def rot6(rotation):
    return rotation[:, :2].T.ravel()


def identity(task='dual_preheld'):
    """Bind datasets/checkpoints to assets AND physics/controller/task sources."""
    paths = [ASSETS / name for name in ('source.json', 'peripherals_source.json', 'sensor_rig.json',
                                      'end_effector.json')] + [LAYOUT_PATH] + [Path(__file__).parent / name for name in
        ('model.py', 'scene.py', 'controller.py', 'env.py', 'layout.py', '__init__.py', 'gripper_model.py', 'sensors.py')]
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    if task not in ('dual_preheld', 'table72', 'left_cycle'):
        raise ValueError('Unknown MuJoCo task')
    if task in ('table72', 'left_cycle'):
        for path in (Path(__file__).parent / 'table_task.py', ASSETS / 'table72_task.json'):
            files[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    if task == 'left_cycle':
        for path in (Path(__file__).parent / 'cycle_task.py', ASSETS / 'left_cycle.json'):
            files[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    domain = {'dual_preheld': DOMAIN, 'table72': 'luoshi-ar5-table72-ag160-d405-zedmini-mujoco-v4',
              'left_cycle': 'luoshi-left-usb-cycle-v1'}[task]
    return dict(domain=domain,
                task=task, source_hashes=files, mujoco=mujoco.__version__,
                mounting=LAYOUT['name'], mounting_calibration=LAYOUT['calibration_status'],
                hardware_compatible=False, gripper_calibrated=False, gripper_model=TOOL['hardware_model_reported'],
                sensor_rig='left-D405-123mm-bracket-fixed-ZED-Mini' if task == 'left_cycle' else 'two-wrist-D405-fixed-shoulder-ZED-Mini',
                sha256=hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest())


class DualInsertionEnv(gym.Env):
    """Preheld left plug/right socket; success requires physical depth and dwell.

    The state is 105D with the same field ordering as the live contract, but its
    domain is deliberately distinct. Images are real MuJoCo RGB at 128x128.
    Exact gripper grasp dynamics, USB electrical contact and real calibration
    are outside this candidate experiment.
    """
    metadata = {'render_modes': ['rgb_array'], 'render_fps': 20}
    image_keys = ('left_wrist', 'right_wrist', 'scene')

    def __init__(self, images=True, max_steps=160):
        self.task_name = 'dual_preheld'
        self.xml = build_scene()
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.model)
        self.images, self.max_steps = images, max_steps
        self.renderers = {}
        self.observation_space = spaces.Dict(dict(state=spaces.Box(-np.inf, np.inf, (1, 105), np.float32),
            **{k: spaces.Box(0, 255, (1, 128, 128, 3), np.uint8) for k in self.image_keys if images}))
        self.action_space = spaces.Box(-1., 1., (12,), np.float32)
        self.nominal_q = []
        for k, side in enumerate(('left', 'right')):
            p = TASK_CENTER + np.array([-.065 if k == 0 else 0., 0., 0.])
            r = Rotation.from_euler('y', np.pi/2 if k == 0 else -np.pi/2).as_matrix()
            self.nominal_q.extend(solve_ik(self.model, side, p, r))
        self.nominal_q = np.asarray(self.nominal_q)
        mujoco.mj_forward(self.model, self.data)
        self.controller = DualController(self.model, self.data)
        self.needs_reset = True

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = dict(options or {})
        spread = float(options.get('spread', 1.))
        if not 0 <= spread <= 3:
            raise ValueError('Reset spread must be in [0, 3]')
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self.nominal_q
        self.reset_poses = {}
        # Both arms are independently perturbed: neither action half is assumed fixed.
        for k, side in enumerate(('left', 'right')):
            p = TASK_CENTER + np.array([-.065 if k == 0 else 0., 0., 0.])
            p += self.np_random.uniform(-1, 1, 3) * [.006, .009, .009] * spread
            r = Rotation.from_euler('y', np.pi/2 if k == 0 else -np.pi/2).as_matrix()
            r = Rotation.from_rotvec(self.np_random.uniform(-.025, .025, 3) * spread).as_matrix() @ r
            q = solve_ik(self.model, side, p, r, self.nominal_q[k*7:k*7+7])
            self.data.qpos[k*7:k*7+7] = q
            self.reset_poses[side] = (p, r)
        mujoco.mj_forward(self.model, self.data)
        self.controller.reset()
        self.steps, self.hold, self.needs_reset = 0, 0, False
        self.episode_contact_max = 0.
        self.previous_potential = self.potential(self.geometry())
        return self.observation(), self.info()

    def geometry(self):
        p, r = pose(self.data, 'left_tcp')
        sp, sr = pose(self.data, 'right_tcp')
        return self.insertion_geometry(p, r, sp, sr)

    @staticmethod
    def insertion_geometry(p, r, sp, sr):
        relative_r = sr.T @ r
        tip = sr.T @ (p + r[:, 2] * PLUG_LENGTH - sp)
        # Conservative full-shaft corner envelope, including rectangular yaw.
        extent = np.abs(relative_r[:2, :2]) @ PLUG_HALF
        slope = np.abs(relative_r[:2, 2]) * min(max(-tip[2], 0), PLUG_LENGTH)
        clear = bool(np.all(np.abs(tip[:2]) + extent + slope <= SOCKET_HALF + .00005))
        return dict(depth_m=float(-tip[2]), lateral_m=float(np.linalg.norm(tip[:2])),
            tilt_rad=float(np.arccos(np.clip(-relative_r[2, 2], -1, 1))),
            shaft_clear=clear, tip_socket=tip.tolist())

    @staticmethod
    def potential(g):
        return -10 * abs(g['depth_m'] - .014) - 20 * g['lateral_m'] - .3 * g['tilt_rad']

    def contacts(self):
        max_force, bad = 0., False
        wrench = np.zeros(6)
        for index, contact in enumerate(self.data.contact):
            mujoco.mj_contactForce(self.model, self.data, index, wrench)
            force = float(np.linalg.norm(wrench[:3]))
            max_force = max(max_force, force)
            names = [self.model.geom(i).name or '' for i in (contact.geom1, contact.geom2)]
            insertion = 'plug' in names and any(n.startswith('socket_') for n in names)
            if not insertion and force > 5:
                bad = True
        return max_force, bad

    def step(self, action):
        if self.needs_reset:
            raise RuntimeError('Reset required after termination/truncation')
        executed = self.controller.accept(action)
        failure, peak = None, 0.
        for _ in range(25):
            self.controller.update()
            mujoco.mj_step(self.model, self.data)
            force, collision = self.contacts()
            peak = max(peak, force)
            if collision:
                failure = 'non_task_collision'
            if force > 60:
                failure = 'contact_force_limit'
            if not np.isfinite(self.data.qpos).all() or any(w.number for w in self.data.warning):
                failure = 'physics_instability'
            if np.any(self.data.qpos < self.model.jnt_range[:, 0] - .005) or np.any(
                    self.data.qpos > self.model.jnt_range[:, 1] + .005):
                failure = 'joint_limit'
            if failure:
                break
        self.steps += 1
        self.episode_contact_max = max(self.episode_contact_max, peak)
        g = self.geometry()
        good = .012 <= g['depth_m'] <= .019 and g['lateral_m'] < .0006 and g['tilt_rad'] < .04 and g['shaft_clear']
        self.hold = self.hold + 1 if good and not failure else 0
        success = self.hold >= 4
        terminated = bool(success or failure)
        truncated = self.steps >= self.max_steps and not terminated
        potential = self.potential(g)
        reward = potential - self.previous_potential - .001 + float(success) - float(bool(failure))
        self.previous_potential = potential
        self.needs_reset = terminated or truncated
        info = self.info()
        info.update(success=success, failure=failure, terminated=terminated, truncated=truncated,
                    executed_action=executed, peak_contact_force_n=peak,
                    label_source='geometry_and_contact', bootstrap_mask=0. if terminated else 1.)
        return self.observation(), float(reward), terminated, truncated, info

    def info(self):
        return dict(domain=DOMAIN, task=self.task_name, geometry=self.geometry(), sim_time_s=float(self.data.time),
                    step=self.steps, episode_contact_max_n=self.episode_contact_max)

    def observation(self):
        states = []
        for k, side in enumerate(('left', 'right')):
            sl = slice(k*7, (k+1)*7)
            base_r = BASE_ROTATIONS[side]
            p, r = pose(self.data, f'{side}_tcp')
            ref_p, ref_r = self.controller.targets[side]
            states.extend(np.r_[self.data.qpos[sl], self.data.qvel[sl],
                base_r.T @ (p - BASES[side]), rot6(base_r.T @ r),
                base_r.T @ (ref_p - BASES[side]), rot6(base_r.T @ ref_r),
                0., 1., self.controller.qref[sl], self.controller.qref_velocity[sl]])
        lp, lr = pose(self.data, 'left_tcp')
        rp, rr = pose(self.data, 'right_tcp')
        states.extend(np.r_[lr.T @ (rp - lp), rot6(lr.T @ rr)])
        obs = dict(state=np.asarray(states, np.float32)[None])
        if self.images:
            obs.update({k: policy_rgb(self, k)[None] for k in self.image_keys})
        return obs

    def render(self, camera='overview', width=960, height=720):
        shape = width, height
        if shape not in self.renderers:
            self.renderers[shape] = mujoco.Renderer(self.model, width=width, height=height)
        renderer = self.renderers[shape]
        renderer.update_scene(self.data, camera=camera)
        return renderer.render().copy()

    def close(self):
        for renderer in self.renderers.values():
            renderer.close()
        self.renderers.clear()


class ScriptedExpert:
    """Geometry-based simulated expert, never represented as a human operator."""
    def __init__(self):
        self.inserting = False

    def action(self, env):
        lp, lr = pose(env.data, 'left_tcp')
        rp, rr = pose(env.data, 'right_tcp')
        desired_rp = TASK_CENTER.copy()
        desired_rr = Rotation.from_euler('y', -np.pi / 2).as_matrix()
        g = env.geometry()
        if g['lateral_m'] < .00018 and g['tilt_rad'] < .012:
            self.inserting = True
        if g['lateral_m'] > .001 or g['tilt_rad'] > .05:
            self.inserting = False
        depth = .014 if self.inserting else -.012
        desired_lp = rp + rr[:, 2] * (PLUG_LENGTH - depth)
        desired_lr = rr @ Rotation.from_euler('y', np.pi).as_matrix()
        actions = []
        for p, r, target_p, target_r in ((lp, lr, desired_lp, desired_lr),
                                        (rp, rr, desired_rp, desired_rr)):
            actions.extend(np.r_[np.clip((target_p - p) / env.controller.translation_scale, -.5, .5),
                np.clip(Rotation.from_matrix(target_r @ r.T).as_rotvec() / env.controller.rotation_scale, -.5, .5)])
        return np.asarray(actions, np.float32)


def make_env(task='dual_preheld', **kwargs):
    if task == 'left_cycle':
        from .cycle_task import LeftCycleEnv
        return LeftCycleEnv(**kwargs)
    if task == 'dual_preheld':
        return DualInsertionEnv(**kwargs)
    if task == 'table72':
        from .table_task import TableInsertionEnv
        return TableInsertionEnv(**kwargs)
    raise ValueError('Unknown MuJoCo task')


def make_expert(task='dual_preheld'):
    if task == 'left_cycle':
        from .cycle_task import CycleExpert
        return CycleExpert()
    if task == 'dual_preheld':
        return ScriptedExpert()
    if task == 'table72':
        from .table_task import TableExpert
        return TableExpert()
    raise ValueError('Unknown MuJoCo task')
