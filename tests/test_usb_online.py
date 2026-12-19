"""A/B episode selection and privileged corrections through ordinary physics."""

import os
import unittest

os.environ.setdefault('MUJOCO_GL', 'egl')
from nubelax_sim.usb_online import DualUSBTrainingEnv, USBScriptedProvider


class USBOnlineTests(unittest.TestCase):
    def test_alternating_stations_and_corrected_action_provenance(self):
        env = DualUSBTrainingEnv()
        env.physics.render_images = False
        try:
            for seed, port in [(700, 'A'), (701, 'B')]:
                env.reset(seed=seed)
                self.assertEqual(env.active_port, port)
                provider = USBScriptedProvider()
                for _ in range(220):
                    env.set_intervention(provider.action(env), source='scripted')
                    _, _, terminated, truncated, info = env.step([0]*6)
                    self.assertEqual(info['active_port'], port)
                    self.assertEqual(info['intervention_source'], 'scripted')
                    self.assertIn('intervene_action', info)
                    if terminated or truncated:
                        break
                self.assertTrue(info['succeed'], info['termination_reason'])
        finally:
            env.close()


if __name__ == '__main__':
    unittest.main()
