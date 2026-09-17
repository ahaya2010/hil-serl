import os
import time
import numpy as np
import gymnasium as gym

from experiments.nubelax_mock.config import TrainConfig as MockTrainConfig


class ScriptedIntervention(gym.Wrapper):
    """Inject an oracle correction to exercise the HIL data path in simulation."""

    def __init__(self, env, every, step_sleep_s=0.0):
        super().__init__(env)
        self.every = every
        self.step_sleep_s = step_sleep_s
        self.steps = 0
        self._observation = None

    def reset(self, **kwargs):
        self.steps = 0
        self._observation, info = self.env.reset(**kwargs)
        return self._observation, info

    def step(self, action):
        self.steps += 1
        intervention = self.every > 0 and self.steps % self.every == 0
        if intervention:
            from nubelax.sim_env import scripted_action
            action = scripted_action(self._observation)
        observation, reward, terminated, truncated, info = self.env.step(action)
        if self.step_sleep_s:
            time.sleep(self.step_sleep_s)
        info = dict(info)
        if intervention:
            info["intervene_action"] = np.asarray(info["executed_action"], dtype=np.float32).copy()
        self._observation = observation
        return observation, reward, terminated, truncated, info

    def close(self):
        return self.env.close()


class TrainConfig(MockTrainConfig):
    def get_environment(self, fake_env=False, save_video=False, classifier=False):
        from nubelax.sim_env import NubelaXSimEnv
        from nubelax.wrappers import NubelaXStateNormalizer, NubelaXZGuardWrapper

        if save_video:
            raise ValueError("Use the stage-three recorder for synchronized video")
        max_episode_steps = int(os.environ.get("NUBELAX_SIM_MAX_EPISODE_STEPS", "160"))
        if max_episode_steps < 1:
            raise ValueError("NUBELAX_SIM_MAX_EPISODE_STEPS must be positive")
        env = NubelaXSimEnv(spec_only=fake_env, max_episode_steps=max_episode_steps)
        every = int(os.environ.get("NUBELAX_SIM_INTERVENTION_EVERY", "0"))
        if every < 0:
            raise ValueError("NUBELAX_SIM_INTERVENTION_EVERY must be non-negative")
        if every > 0 and not fake_env:
            step_sleep_s = float(os.environ.get("NUBELAX_SIM_STEP_SLEEP_S", "0"))
            if step_sleep_s < 0:
                raise ValueError("NUBELAX_SIM_STEP_SLEEP_S must be non-negative")
            env = ScriptedIntervention(env, every, step_sleep_s=step_sleep_s)
        stats_path = os.environ.get("NUBELAX_STATE_STATS")
        if stats_path and not fake_env:
            env = NubelaXStateNormalizer(env, stats_path)
        use_guard = os.environ.get("NUBELAX_Z_GUARD", "0").lower() in {"1", "true", "yes"}
        if use_guard and not fake_env:
            env = NubelaXZGuardWrapper(env)
        return env
