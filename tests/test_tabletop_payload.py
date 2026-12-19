import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from tabletop_pick.payload import fit_static_payload, flange_observation


class PayloadTests(unittest.TestCase):
    def observations(self):
        mass, com = .14, np.array([.06, -.03, .02])
        force_bias, torque_bias = np.array([1., -.7, .8]), np.array([.1, -.2, .05])
        rows = []
        for x, y in [(0, 0), (15, 0), (-15, 0), (0, 15), (0, -15), (0, 0), (0, 0), (0, 0)]:
            r = Rotation.from_euler('xy', [x + 35, y + 10], degrees=True).as_matrix()
            g = r.T @ np.array([0., 0., 9.81])
            wrench = np.r_[mass * g + force_bias, np.cross(mass * com, g) + torque_bias]
            rows.append({'support_gravity_F': g, 'wrench_F': wrench})
        return rows

    def test_recovers_mass_and_com_despite_constant_bias(self):
        report = fit_static_payload(self.observations())
        self.assertTrue(report['mass_com_candidate_qualified'], report['rejection_reasons'])
        self.assertAlmostEqual(report['added_mass_kg'], .14)
        np.testing.assert_allclose(report['added_com_F_m'], [.06, -.03, .02], atol=1e-10)
        self.assertFalse(report['inertia_identified'])
        self.assertFalse(report['parameter_write_ready'])

    def test_repeated_single_orientation_is_not_identification(self):
        with self.assertRaisesRegex(ValueError, 'rank deficient'):
            fit_static_payload([self.observations()[0]] * 8)

    def test_pose_dependent_cable_force_rejects_candidate(self):
        rows = self.observations()
        rows[1]['wrench_F'] = rows[1]['wrench_F'] + [2, -3, 1, 0, 0, 0]
        self.assertFalse(fit_static_payload(rows)['mass_com_candidate_qualified'])

    def test_moment_transfers_from_stiffness_origin_to_flange(self):
        f_t_ee = np.eye(4)
        f_t_ee[2, 3] = .1
        o_t_f = np.eye(4)
        o_t_f[:3, :3] = Rotation.from_euler('xyz', [.3, .4, .5]).as_matrix()
        o_t_f[:3, 3] = [.4, .5, .6]
        state = {'O_T_EE': (o_t_f @ f_t_ee).flatten(order='F'),
                 'F_T_EE': f_t_ee.flatten(order='F'), 'EE_T_K': np.eye(4).flatten(order='F'),
                 'K_F_ext_hat_K': [2., 0., 0., 0., 0., 0.]}
        _, wrench = flange_observation(state, [0, 0, -9.81])
        np.testing.assert_allclose(wrench, [2, 0, 0, 0, .2, 0], atol=1e-10)

    def test_tilted_mount_gravity_is_not_assumed_to_be_base_z(self):
        state = {'O_T_EE': np.eye(4).flatten(order='F'),
                 'F_T_EE': np.eye(4).flatten(order='F'),
                 'EE_T_K': np.eye(4).flatten(order='F'), 'K_F_ext_hat_K': [0.] * 6}
        gravity = np.array([0., 9.81 / np.sqrt(2), -9.81 / np.sqrt(2)])
        support, _ = flange_observation(state, gravity)
        np.testing.assert_allclose(support, -gravity)
        for invalid in ([0, 0, 0], [0, 0, float('nan')], [0, 0, -1]):
            with self.assertRaisesRegex(ValueError, 'verified gravity'):
                flange_observation(state, invalid)


if __name__ == '__main__':
    unittest.main()
