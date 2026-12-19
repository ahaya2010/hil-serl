"""Offline FR3 conversion contract. No transport or robot control is implemented."""

import numpy as np
from .policy_schema import (SpecOnlyEnv, finite, transform, pack_observation,
                            shift_wrench, select_action, accept_action)


def franka_transform(values):
    """libfranka's 16 column-major coefficients, with explicit frame names."""
    return transform(finite(values, (16,), 'Franka transform').reshape(4, 4, order='F'))


class FR3PreheldEnv(SpecOnlyEnv):
    def __init__(self, spec_only=True):
        super().__init__('fr3')
        if not spec_only:
            raise NotImplementedError('P2 provides offline conversion only; live FR3 transport requires P8')

    @staticmethod
    def convert_observation(raw):
        # EE/K are driver-reported frames. TCP is separately calibrated.
        base_T_ee = franka_transform(raw['O_T_EE'])
        base_T_tcp = base_T_ee @ franka_transform(raw['EE_T_TCP'])
        base_T_sensor = base_T_ee @ franka_transform(raw['EE_T_K'])
        twist_ee = finite(raw['O_dP_EE'], (6,), 'EE twist')
        velocity = np.r_[twist_ee[:3] + np.cross(twist_ee[3:], base_T_tcp[:3, 3] - base_T_ee[:3, 3]),
                         twist_ee[3:]]
        corrected = finite(raw['K_F_ext_hat_K'], (6,), 'K wrench') - finite(raw['wrench_bias_K'], (6,), 'K bias')
        wrench = shift_wrench(corrected, base_T_sensor, base_T_tcp[:3, 3])
        units = {'length_unit': 'm', 'angle_unit': 'rad', 'force_unit': 'N',
                 'torque_unit': 'Nm', 'linear_velocity_unit': 'm/s', 'angular_velocity_unit': 'rad/s'}
        if any(raw[key] != unit for key, unit in units.items()):
            raise ValueError('FR3 packet units do not match the policy contract')
        if raw['gripper_source'] not in ('measured', 'configured'):
            raise ValueError('Gripper feedback/configuration source must be explicit')
        for key in ('observation_timestamp_ns', 'camera_timestamp_ns'):
            values = raw[key].values() if isinstance(raw[key], dict) else [raw[key]]
            if any(not isinstance(v, int) or v < 0 for v in values):
                raise ValueError('Timestamps must be nonnegative integer nanoseconds')
        if set(raw['camera_timestamp_ns']) != {'wrist_1', 'wrist_2'}:
            raise ValueError('Both camera timestamps are required')
        obs = pack_observation(base_T_tcp[:3, 3], base_T_tcp[:3, :3], velocity, wrench,
                               raw['gripper_width_m'], raw['images'], raw['image_color_order'])
        info = {'schema': 'fr3-preheld-v1', 'backend': 'fr3-offline',
                'calibration_id': raw['calibration_id'], 'gripper_source': raw['gripper_source'],
                'observation_timestamp_ns': raw['observation_timestamp_ns'],
                'camera_timestamp_ns': dict(raw['camera_timestamp_ns']),
                'observation_clock': raw['timestamp_clock'],
                'wrench_source': 'K_F_ext_hat_K minus declared K bias; rotated to base, shifted to TCP',
                'wrench_bias_K': np.asarray(raw['wrench_bias_K']).copy(),
                'raw_wrench_K': np.asarray(raw['K_F_ext_hat_K']).copy()}
        return obs, info

    @staticmethod
    def prepare_action(raw, action, base_T_fixture, workspace_low, workspace_high,
                       intervention=None, source='none'):
        base_T_tcp = franka_transform(raw['O_T_EE']) @ franka_transform(raw['EE_T_TCP'])
        selected = select_action(action, intervention, source)
        executed, pos, rot = accept_action(selected, base_T_tcp[:3, 3], base_T_tcp[:3, :3],
                                          base_T_fixture, workspace_low, workspace_high)
        target = np.eye(4); target[:3, :3], target[:3, 3] = rot, pos
        result = {'target_base_T_tcp': target, 'executed_action': executed,
                  'intervention_source': source, 'command_frame': 'base', 'sent_to_robot': False}
        if intervention is not None:
            result['intervene_action'] = executed.copy()
        return result
