from experiments.config import DefaultTrainingConfig


class TrainConfig(DefaultTrainingConfig):
    image_keys = ['wrist_1', 'wrist_2']
    classifier_keys = image_keys
    setup_mode = 'single-arm-fixed-gripper'
    max_traj_length = 200

    def get_environment(self, fake_env=False, save_video=False, classifier=False):
        from nubelax.fr3_env import FR3PreheldEnv
        return FR3PreheldEnv(spec_only=fake_env)
