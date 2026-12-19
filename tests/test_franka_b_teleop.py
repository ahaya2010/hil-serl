"""Offline checks for wrong-robot, stale calibration and unsafe startup rejection."""

import copy
import importlib.util
from pathlib import Path
import unittest

import numpy as np

spec = importlib.util.spec_from_file_location(
    'franka_b_teleop', Path(__file__).resolve().parents[1]/'scripts/franka_b_teleop.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class StartupChecks(unittest.TestCase):
    def setUp(self):
        identity = np.eye(4).flatten(order='F').tolist()
        self.limits = dict(expected_robot_model='test model', expected_m_ee_kg=.73,
                           expected_m_load_kg=0, q_min=[-1]*7, q_max=[1]*7,
                           force_limit_N=5, torque_limit_Nm=2, EE_T_TCP=identity,
                           reviewed_reference_pose=identity, reviewed_workspace_radius_m=.02,
                           reviewed_workspace_angle_rad=.05236,
                           workspace_low=[-.02]*3, workspace_high=[.02]*3)
        self.state = dict(server_version=10, model_description='test model', has_errors=False,
                          robot_mode=1, m_ee_kg=.73, m_load_kg=0, q=[0]*7, dq=[0]*7,
                          O_T_EE=identity, K_F_ext_hat_K=[0]*6)
        for key, values in dict(F_T_EE=identity, EE_T_K=identity, F_x_Cee=[0]*3,
                                F_x_Cload=[0]*3, I_ee=[0]*9, I_load=[0]*9).items():
            self.limits[key] = values
            self.state[key] = values

    def test_baseline_and_pose(self):
        module.validate_state(self.state, self.limits)
        for field, value in [('server_version', 9), ('model_description', 'wrong'),
                             ('m_ee_kg', 1.05), ('has_errors', True), ('robot_mode', 2),
                             ('dq', [.02]*7), ('q', [2]*7),
                             ('K_F_ext_hat_K', [2, 2, 0, 0, 0, 0]),
                             ('K_F_ext_hat_K', [0, 0, 0, .8, .8, 0]),
                             ('K_F_ext_hat_K', [float('nan')]*6)]:
            with self.subTest(field=field, value=value):
                changed = copy.deepcopy(self.state)
                changed[field] = value
                with self.assertRaises(ValueError):
                    module.validate_state(changed, self.limits)
        moved = copy.deepcopy(self.state)
        moved['O_T_EE'][12] = .021
        with self.assertRaises(ValueError):
            module.validate_state(moved, self.limits)
        rotated = copy.deepcopy(self.state)
        angle = .1
        pose = np.eye(4)
        pose[:2, :2] = [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
        rotated['O_T_EE'] = pose.flatten(order='F').tolist()
        with self.assertRaises(ValueError):
            module.validate_state(rotated, self.limits)

    def test_identity_mode_mounting(self):
        mounting = {'orientation': dict(roll=.8, pitch=-.1, yaw=.4)}
        job = dict(control_serial='right-test-serial', mounting_rpy_rad=mounting['orientation'])
        system = dict(controlSerialNumber='right-test-serial', status='Started',
                      operatingMode={'status': 'Execution'})
        module.validate_identity(job, system, mounting, {'status': 'Active'}, {})
        for changed_system, changed_mount, fci, recovery in [
                ({**system, 'controlSerialNumber': 'left-test-serial'}, mounting, {'status': 'Active'}, {}),
                ({**system, 'operatingMode': {'status': 'Programming'}}, mounting, {'status': 'Active'}, {}),
                (system, {'orientation': dict(roll=-.8, pitch=-.1, yaw=.4)}, {'status': 'Active'}, {}),
                (system, mounting, {'status': 'Inactive'}, {}),
                (system, mounting, {'status': 'Active'}, {'fault': True})]:
            with self.assertRaises(ValueError):
                module.validate_identity(job, changed_system, changed_mount, fci, recovery)


if __name__ == '__main__':
    unittest.main()
