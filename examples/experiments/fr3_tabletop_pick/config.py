from experiments.config import DefaultTrainingConfig


class TrainConfig(DefaultTrainingConfig):
    image_keys = ['wrist_1', 'side_policy']
    classifier_keys = ['side_classifier']
    setup_mode = 'single-arm-learned-gripper'
    random_steps = 0
    max_traj_length = 150

    def get_environment(self, fake_env=False, save_video=False, classifier=False):
        from tabletop_pick.env import TabletopPickEnv
        return TabletopPickEnv(spec_only=fake_env)
