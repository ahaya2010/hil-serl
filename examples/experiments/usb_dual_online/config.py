"""One online SAC policy for episodic insertion into both USB stations."""

import os

from experiments.usb_sim.config import TrainConfig as USBConfig


class TrainConfig(USBConfig):
    max_traj_length = 220
    # P7 shared-policy BC baseline uses the online SAC encoder and image crop.
    bc_encoder_type = 'resnet-pretrained'
    bc_image_augmentation = True

    def get_environment(self, fake_env=False, save_video=False, classifier=False,
                        reward_mode='oracle', classifier_checkpoint=None, task_config_path=None):
        from nubelax_sim.usb_online import DualUSBTrainingEnv
        if save_video or reward_mode != 'oracle' or classifier_checkpoint:
            raise ValueError('USB online training requires explicit physical oracle reward')
        return DualUSBTrainingEnv(spec_only=fake_env, config_path=task_config_path,
                                  render_backend=os.environ.get('MUJOCO_GL', 'egl'))
