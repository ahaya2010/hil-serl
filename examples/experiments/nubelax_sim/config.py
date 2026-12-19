import os
from experiments.config import DefaultTrainingConfig


class TrainConfig(DefaultTrainingConfig):
    image_keys = ['wrist_1', 'wrist_2']
    classifier_keys = image_keys
    setup_mode = 'single-arm-fixed-gripper'
    encoder_type = 'resnet-pretrained'
    max_traj_length = 200
    replay_buffer_capacity = 20000
    batch_size = 64

    def get_environment(self, fake_env=False, save_video=False, classifier=False,
                        reward_mode="oracle", classifier_checkpoint=None):
        from nubelax_sim.insertion_env import NubelaXSimEnv
        if reward_mode not in ('oracle', 'classifier'):
            raise ValueError('Unknown reward mode')
        if reward_mode == 'classifier' and not classifier_checkpoint:
            raise ValueError('Classifier reward requires an explicit checkpoint run directory')
        if fake_env:
            return NubelaXSimEnv(spec_only=True)
        if save_video:
            raise NotImplementedError('Use scripts/collect_sim_demos.py for atomic episode/video recording')
        # Legacy callers pass classifier=True generically. Reward stays explicitly
        # oracle for this task; no checkpoint is silently replaced with an oracle.
        env = NubelaXSimEnv(render_backend=os.environ.get('MUJOCO_GL', 'egl'))
        if reward_mode == 'classifier':
            from nubelax_sim.reward import load_classifier_reward
            try:
                return load_classifier_reward(env, classifier_checkpoint)
            except Exception:
                env.close()
                raise
        return env
