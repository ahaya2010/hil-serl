from experiments.nubelax_mock.config import TrainConfig as MockTrainConfig


class TrainConfig(MockTrainConfig):
    def get_environment(self, fake_env=False, save_video=False, classifier=False):
        from nubelax.sim_env import NubelaXSimEnv
        if save_video:
            raise ValueError("Use the stage-three recorder for synchronized video")
        return NubelaXSimEnv(spec_only=fake_env)
