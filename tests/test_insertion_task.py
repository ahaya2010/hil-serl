"""Task counterexamples and real MuJoCo environment boundaries."""

import copy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation
from nubelax_sim.task import InsertionTask, insertion_geometry
from nubelax_sim.insertion_env import NubelaXSimEnv, DEFAULT_CONFIG
from nubelax_sim.expert import oracle_action


class OracleTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads(DEFAULT_CONFIG.read_text())
        self.good = {'depth_m': .0155, 'lateral_m': .0001, 'tilt_rad': .001, 'shaft_clear': True}

    def test_continuous_hold_and_reset_on_near_miss(self):
        task = InsertionTask(self.config)
        self.assertEqual(task.update(0, self.good, 0, 0), 'running')
        self.assertEqual(task.update(.199, self.good, 0, 0), 'running')
        shallow = {**self.good, 'depth_m': .0149}
        self.assertEqual(task.update(.2, shallow, 0, 0), 'running')
        self.assertEqual(task.update(.3, self.good, 0, 0), 'running')
        self.assertEqual(task.update(.499, self.good, 0, 0), 'running')
        self.assertEqual(task.update(.5, self.good, 0, 0), 'success')

    def test_shallow_above_outside_and_tilt_are_not_success(self):
        for change in ({'depth_m':-.001},{'depth_m':.0149},{'lateral_m':.00021},{'tilt_rad':.018}):
            task = InsertionTask(self.config)
            g = {**self.good, **change}
            self.assertEqual(task.update(0,g,0,0), 'running')
            self.assertEqual(task.update(1,g,0,0), 'running')

    def test_through_wall_and_over_depth_rejected(self):
        for g in ({**self.good,'shaft_clear':False},{**self.good,'depth_m':.04}):
            self.assertEqual(InsertionTask(self.config).update(0,g,0,0), 'invalid_geometry')
        self.assertEqual(InsertionTask(self.config).update(0,self.good,0,0,penetration=-.001), 'invalid_geometry')

    def test_force_takes_priority_over_success(self):
        task = InsertionTask(self.config)
        task.update(0,self.good,0,0)
        self.assertEqual(task.update(.3,self.good,10.1,0), 'force_limit')

    def test_stall_requires_force_inward_command_and_no_progress(self):
        g = {**self.good,'depth_m':.002}
        task = InsertionTask(self.config)
        self.assertEqual(task.update(0,g,3,.001), 'running')
        self.assertEqual(task.update(.999,g,3,.001), 'running')
        self.assertEqual(task.update(1.,g,3,.001), 'stagnation')
        for speed in (0,-.001):
            task = InsertionTask(self.config)
            self.assertEqual(task.update(0,g,3,speed), 'running')
            self.assertEqual(task.update(2,g,3,speed), 'running')
        task = InsertionTask(self.config)
        task.update(0,g,3,.001)
        task.update(.8,{**g,'depth_m':.0023},3,.001)
        self.assertEqual(task.update(1.1,{**g,'depth_m':.0023},3,.001),'running')

    def test_geometry_in_rotated_fixture(self):
        c = copy.deepcopy(self.config)
        rotation = Rotation.from_euler('xyz',[.2,-.3,.6]).as_matrix()
        c['fixture_quaternion_xyzw'] = Rotation.from_matrix(rotation).as_quat().tolist()
        tool = rotation @ Rotation.from_euler('x',np.pi).as_matrix()
        p = np.array(c['hole_center']) + rotation @ np.array([.0001,0,.0045])
        g = insertion_geometry(p,tool,c)
        self.assertAlmostEqual(g['depth_m'],.0155)
        self.assertAlmostEqual(g['lateral_m'],.0001)
        self.assertLess(g['tilt_rad'],1e-7)
        self.assertTrue(g['shaft_clear'])


class TaskEnvTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = NubelaXSimEnv()

    @classmethod
    def tearDownClass(cls):
        cls.env.close()

    def test_reset_seed_and_observation_copy(self):
        first, i1 = self.env.reset(seed=18)
        second, i2 = self.env.reset(seed=18)
        np.testing.assert_array_equal(first['state'], second['state'])
        # GPU rasterization can round a colour channel one uint8 level either way.
        for key in ('wrist_1', 'wrist_2'):
            np.testing.assert_allclose(first[key], second[key], rtol=0, atol=1)
        self.assertNotEqual(i1['episode_id'],i2['episode_id'])
        _, i3 = self.env.reset(seed=19)
        self.assertNotEqual(i1['randomization'],i3['randomization'])
        before = {k:v.copy() for k,v in second.items()}
        self.env.step(np.zeros(6))
        for key in second: np.testing.assert_array_equal(second[key],before[key])

    def test_success_and_terminal_mask(self):
        self.env.reset(seed=0)
        for _ in range(200):
            obs,r,t,tr,i = self.env.step(oracle_action(self.env))
            self.assertTrue(self.env.observation_space.contains(obs))
            if t or tr: break
        self.assertTrue(i['succeed'])
        self.assertEqual(r,1.)
        self.assertTrue(t); self.assertFalse(tr)
        self.assertEqual(i['masks'],0.)
        self.assertGreaterEqual(i['success_hold_s'], .2-1e-9)
        with self.assertRaises(RuntimeError): self.env.step(np.zeros(6))

    def test_time_limit_bootstraps(self):
        self.env.reset(seed=0)
        for _ in range(200): obs,r,t,tr,i = self.env.step(np.zeros(6))
        self.assertFalse(t); self.assertTrue(tr)
        self.assertFalse(i['succeed']); self.assertEqual(r,0.)
        self.assertEqual(i['masks'],1.)
        self.assertTrue(i['dones'])
        self.assertEqual(i['termination_reason'],'time_limit')

    def test_intervention_once_and_timestamps(self):
        self.env.reset(seed=0)
        self.env.set_intervention([2,0,0,0,0,0])
        _,_,_,_,i = self.env.step(np.zeros(6))
        np.testing.assert_array_equal(i['executed_action'],[1,0,0,0,0,0])
        np.testing.assert_array_equal(i['intervene_action'],i['executed_action'])
        self.assertEqual(i['intervention_source'],'scripted')
        self.assertLess(i['action_timestamp_ns'],i['observation_timestamp_ns'])
        self.assertEqual(i['camera_timestamp_ns']['wrist_1'],i['observation_timestamp_ns'])
        _,_,_,_,i = self.env.step(np.zeros(6))
        self.assertNotIn('intervene_action',i)
        self.assertEqual(i['intervention_source'],'none')

    def test_out_of_workspace_fails_without_accepting_command(self):
        from nubelax.policy_schema import WorkspaceViolation
        self.env.reset(seed=0)
        before = self.env.physics.data.qpos.copy()
        with patch.object(self.env.physics.controller,'accept',side_effect=WorkspaceViolation('outside')):
            _,r,t,tr,i = self.env.step(np.zeros(6))
        self.assertTrue(t); self.assertFalse(tr); self.assertEqual(r,0.)
        self.assertEqual(i['termination_reason'],'workspace_or_joint_limit')
        self.assertFalse(i['command_accepted'])
        self.assertEqual(i['masks'],0.)
        np.testing.assert_array_equal(before,self.env.physics.data.qpos)

    def test_physics_exception_requires_reset(self):
        self.env.reset(seed=0)
        with patch.object(self.env.physics,'step',side_effect=FloatingPointError('injected')):
            with self.assertRaises(FloatingPointError): self.env.step(np.zeros(6))
        with self.assertRaises(RuntimeError): self.env.step(np.zeros(6))


if __name__ == '__main__':
    unittest.main()
