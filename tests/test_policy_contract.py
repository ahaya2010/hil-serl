"""Shared offline contract checks with independent numeric fixture expectations."""

import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np
from scipy.spatial.transform import Rotation
from nubelax import policy_schema as schema
from nubelax.fr3_env import FR3PreheldEnv

ROOT = Path(__file__).resolve().parents[1]
FIXTURE_PATH = Path(os.environ.get('FR3_CONTRACT_FIXTURES', ROOT / 'tests/fixtures/fr3_policy_contract.json'))
SCHEMA_PATH = Path(os.environ.get('FR3_POLICY_SCHEMA', ROOT / 'configs/fr3_preheld/policy_schema.json'))


def fixture():
    f = json.loads(FIXTURE_PATH.read_text())
    raw = copy.deepcopy(f['raw'])
    raw['images'] = {k: np.full((128, 128, 3), value, np.uint8) for k, value in f['raw_image_colors'].items()}
    return f, raw


class ContractTests(unittest.TestCase):
    def test_frozen_schema(self):
        spec = json.loads(SCHEMA_PATH.read_text())
        self.assertEqual(spec['schema_id'], schema.SCHEMA_ID)
        self.assertEqual(spec['state']['fields'], schema.STATE_FIELDS)
        np.testing.assert_array_equal(spec['action']['scale'], schema.ACTION_SCALE)
        self.assertEqual(spec['action']['period_s'], 1 / schema.POLICY_HZ)
        self.assertEqual(spec['images']['color'], 'RGB')
        self.assertEqual(spec['images']['keys'], list(schema.CAMERA_KEYS))

    def test_marked_state_slices(self):
        state = schema.pack_state([1, 2, 3], Rotation.from_euler('xyz', [.1, .2, .3]).as_matrix(),
                                  np.arange(7, 13), np.arange(13, 19), .019)[0]
        np.testing.assert_allclose(state, [1,2,3,.1,.2,.3,7,8,9,10,11,12,13,14,15,16,17,18,.019], atol=1e-7)
        self.assertEqual(state.dtype, np.float32)

    def test_fr3_velocity_wrench_and_rgb(self):
        f, raw = fixture()
        obs, info = FR3PreheldEnv.convert_observation(raw)
        np.testing.assert_allclose(obs['state'][0], f['expected_state'], atol=1e-6)
        for key in schema.CAMERA_KEYS:
            np.testing.assert_array_equal(obs[key][0, 0, 0], f['expected_rgb'][key])
            self.assertFalse(np.shares_memory(obs[key], raw['images'][key]))
        self.assertEqual(info['gripper_source'], 'configured')
        self.assertEqual(info['camera_timestamp_ns'], raw['camera_timestamp_ns'])

    def test_both_backends_same_observation(self):
        f, raw = fixture()
        hardware_obs, _ = FR3PreheldEnv.convert_observation(raw)
        expected = np.array(f['expected_state'])
        simulated = schema.pack_observation(expected[:3], Rotation.from_euler('xyz', expected[3:6]).as_matrix(),
                                            expected[6:12], expected[12:18], expected[18],
                                            {k: np.full((128,128,3), v, np.uint8) for k, v in f['expected_rgb'].items()}, 'RGB')
        for key in hardware_obs:
            np.testing.assert_allclose(hardware_obs[key], simulated[key], atol=1e-6)

    def test_quaternion_orders_and_transform_inverse(self):
        q = np.sqrt(.5)
        expected = np.array([[0,-1,0],[1,0,0],[0,0,1]])
        np.testing.assert_allclose(schema.quaternion_matrix([0,0,q,q], 'xyzw'), expected, atol=1e-12)
        np.testing.assert_allclose(schema.quaternion_matrix([q,0,0,q], 'wxyz'), expected, atol=1e-12)
        f, _ = fixture(); p = f['point_transform']
        np.testing.assert_allclose(schema.transform_point(p['local'], p['base_T_frame']), p['base'], atol=1e-12)
        np.testing.assert_allclose(schema.transform_point(p['base'], p['base_T_frame'], inverse=True), p['local'], atol=1e-12)
        with self.assertRaises(ValueError): schema.quaternion_matrix([1,2,3,4], 'xyzw')

    def test_base_translation_left_rotation_and_scale(self):
        _, raw = fixture()
        action = [1,0,0,1,0,0]
        result = FR3PreheldEnv.prepare_action(raw, action, np.eye(4), [-1]*3, [1]*3)
        t = result['target_base_T_tcp']
        np.testing.assert_allclose(t[:3,3], [.402,-.1,.3], atol=1e-12)
        c, s = np.cos(.02), np.sin(.02)
        expected = [[0,-1,0],[c,0,-s],[s,0,c]]
        np.testing.assert_allclose(t[:3,:3], expected, atol=1e-12)
        self.assertFalse(result['sent_to_robot'])
        np.testing.assert_allclose(Rotation.from_matrix(t[:3,:3] @ np.array([[0,1,0],[-1,0,0],[0,0,1]])).as_rotvec(), [.02,0,0], atol=1e-12)

    def test_intervention_clipping_in_rotated_workspace(self):
        _, raw = fixture()
        frame = np.array([[0,-1,0,.4],[1,0,0,-.1],[0,0,1,.3],[0,0,0,1]])
        result = FR3PreheldEnv.prepare_action(raw, np.zeros(6), frame, [-.001]*3, [.001]*3,
                                            intervention=[9,0,0,0,0,0], source='scripted')
        np.testing.assert_allclose(result['executed_action'], [.5,0,0,0,0,0], atol=1e-7)
        np.testing.assert_array_equal(result['intervene_action'], result['executed_action'])
        plain = FR3PreheldEnv.prepare_action(raw, np.zeros(6), frame, [-.001]*3, [.001]*3)
        self.assertNotIn('intervene_action', plain)

    def test_rotated_workspace_clips_ray_without_amplifying_axes(self):
        frame = np.eye(4)
        frame[:3,:3] = Rotation.from_euler('z',.6).as_matrix()
        action = np.array([1,-.2,.4,.1,.2,.3])
        executed, target, _ = schema.accept_action(action,np.zeros(3),np.eye(3),frame,
                                                   [-.0007]*3,[.0007]*3)
        self.assertTrue(np.all(np.abs(executed) <= 1))
        self.assertTrue(np.all(np.abs(frame[:3,:3].T @ target) <= .0007+1e-12))
        np.testing.assert_allclose(np.cross(target,action[:3]),0,atol=1e-12)

    def test_reject_units_color_and_malformed_state(self):
        _, raw = fixture()
        for field, value in [('length_unit','mm'),('angle_unit','deg'),('image_color_order','unknown'),('gripper_source','guess')]:
            bad = copy.deepcopy(raw); bad[field] = value
            with self.assertRaises(ValueError): FR3PreheldEnv.convert_observation(bad)
        bad = copy.deepcopy(raw); bad['O_dP_EE'][0] = np.nan
        with self.assertRaises(ValueError): FR3PreheldEnv.convert_observation(bad)
        for bad in ([np.nan]*6, [0]*7):
            with self.assertRaises(ValueError): schema.select_action(bad)

    def test_transition_bootstrap_semantics(self):
        self.assertEqual(schema.transition_flags(False,True), {'dones':True,'masks':1.})
        self.assertEqual(schema.transition_flags(True,False), {'dones':True,'masks':0.})
        self.assertEqual(schema.transition_flags(False,False), {'dones':False,'masks':1.})

    def test_spec_only_fresh_process_has_no_hardware_effects(self):
        code = '''
import importlib.abc, sys, socket
from unittest.mock import patch
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in {'mujoco','rospy','roslaunch','pynput','pyrealsense2','pyspacemouse','franka_env'}:
            raise AssertionError('Hardware/simulator import: '+fullname)
sys.meta_path.insert(0, Block())
from experiments.mappings import CONFIG_MAPPING
with patch.object(socket.socket, 'connect', side_effect=AssertionError('Network access')):
    envs = [CONFIG_MAPPING[k]().get_environment(fake_env=True, classifier=True) for k in ('nubelax_sim','fr3_preheld')]
    assert envs[0].observation_space == envs[1].observation_space
    assert envs[0].action_space == envs[1].action_space
    for env in envs:
        for call in (lambda: env.reset(), lambda: env.step([0]*6)):
            try: call()
            except RuntimeError: pass
            else: raise AssertionError('spec-only operation succeeded')
        env.close()
assert 'nubelax_sim.env' not in sys.modules
print('PASS spec-only isolated')
'''
        env = os.environ.copy(); env['PYTHONPATH'] = str(ROOT / 'examples')
        subprocess.run([sys.executable, '-c', code], env=env, cwd='/tmp', check=True, capture_output=True, text=True)


if __name__ == '__main__':
    unittest.main()
