import os

from experiments.nubelax_mock.config import TrainConfig as MockTrainConfig


class TrainConfig(MockTrainConfig):
    def get_environment(self, fake_env=False, save_video=False, classifier=False):
        from nubelax.sim_env import NubelaXSimEnv
        from nubelax.wrappers import NubelaXStateNormalizer, NubelaXZGuardWrapper

        if save_video:
            raise ValueError("Use the stage-three recorder for synchronized video")
        env = NubelaXSimEnv(spec_only=fake_env)
        stats_path = os.environ.get("NUBELAX_STATE_STATS")
        if stats_path and not fake_env:
            env = NubelaXStateNormalizer(env, stats_path)
        use_guard = os.environ.get("NUBELAX_Z_GUARD", "0").lower() in {"1", "true", "yes"}
        if use_guard and not fake_env:
            env = NubelaXZGuardWrapper(env)
        return env
