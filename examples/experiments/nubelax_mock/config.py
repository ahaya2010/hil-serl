import os
import gymnasium as gym
import numpy as np

from experiments.config import DefaultTrainingConfig
from nubelax.env import NubelaXRobotEnv


class ScriptedIntervention(gym.Wrapper):
    """Explicit mock-only correction injection to verify demo-buffer routing."""

    def __init__(self, env, every):
        super().__init__(env)
        self.every = every
        self.steps = 0

    def step(self, action):
        self.steps += 1
        if self.steps % self.every == 0:
            self.env.set_intervention(np.zeros(6, dtype=np.float32))
        return self.env.step(action)


class TrainConfig(DefaultTrainingConfig):
    image_keys = ["wrist_1", "wrist_2"]
    classifier_keys = image_keys
    setup_mode = "single-arm-fixed-gripper"
    encoder_type = "resnet-pretrained"
    batch_size = 4
    replay_buffer_capacity = 2048
    training_starts = 20
    steps_per_update = 2
    checkpoint_period = 5
    buffer_period = 100
    log_period = 10
    wait_for_actor = True

    def get_environment(self, fake_env=False, save_video=False, classifier=False):
        if save_video:
            raise ValueError("The mock records JSONL; real camera video is not available")
        env = NubelaXRobotEnv(
            server_url=os.environ.get("NUBELAX_MOCK_URL", "http://127.0.0.1:5100"),
            spec_only=fake_env,
            log_dir=None if fake_env else os.environ.get("NUBELAX_LOG_DIR"),
        )
        every = int(os.environ.get("NUBELAX_MOCK_INTERVENTION_EVERY", "0"))
        if every > 0 and not fake_env:
            env = ScriptedIntervention(env, every)
        return env
