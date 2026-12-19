"""Vertical station A, with both USB sockets present in camera images."""

import os

from experiments.usb_sim.config import TrainConfig as USBConfig


class TrainConfig(USBConfig):
    target_port = 'A'
    max_traj_length = 220

    def get_environment(self, fake_env=False, save_video=False, classifier=False,
                        reward_mode='oracle', classifier_checkpoint=None):
        from nubelax_sim.dual_usb import DualUSBEnv
        if save_video or reward_mode != 'oracle' or classifier_checkpoint:
            raise ValueError('Use the dual USB runner with explicit physical success evaluation')
        return DualUSBEnv(target_port=self.target_port, spec_only=fake_env,
                          render_backend=os.environ.get('MUJOCO_GL', 'egl'))
