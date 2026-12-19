"""Preheld USB insertion; same policy cameras and actions as nubelax_sim."""

import os

from experiments.nubelax_sim.config import TrainConfig as BaseConfig


class TrainConfig(BaseConfig):
    max_traj_length = 300
    bc_encoder_type = 'small-cnn'
    # This narrow, calibrated-view task requires subpixel socket alignment.
    # Keep pixel calibration intact; broader camera generalization is separate.
    bc_image_augmentation = False

    def get_environment(self, fake_env=False, save_video=False, classifier=False,
                        reward_mode='oracle', classifier_checkpoint=None):
        from nubelax_sim.usb_task import USBInsertionEnv
        if reward_mode != 'oracle' or classifier_checkpoint:
            raise ValueError('USB reward uses rectangular physical task checks')
        if save_video:
            raise ValueError('Use scripts/run_usb_policy.py to record USB rollouts')
        return USBInsertionEnv(spec_only=fake_env, render_backend=os.environ.get('MUJOCO_GL', 'egl'))
