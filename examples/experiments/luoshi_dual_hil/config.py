"""AR-5 dual-arm fixed-gripper learning; specification mode opens no devices."""

import os

from experiments.config import DefaultTrainingConfig
from luoshi_env.contract import CAMERAS, load_config
from luoshi_env.env import DualHILEnv


class TrainConfig(DefaultTrainingConfig):
    image_keys = list(CAMERAS)
    classifier_keys = []
    setup_mode = 'dual-arm-fixed-gripper'
    random_steps = 0
    batch_size = 64
    replay_buffer_capacity = 50000
    training_starts = 100
    checkpoint_period = 500
    buffer_period = 0
    wait_for_actor = True
    precompile_learner = True
    durable_buffer_commits = True

    def __init__(self):
        path = os.environ.get('LUOSHI_HIL_CONFIG')
        if not path:
            raise ValueError('Use scripts/luoshi_hil.py or set LUOSHI_HIL_CONFIG')
        self.task = load_config(path)
        self.config_path = path
        self.max_traj_length = round(self.task['max_episode_seconds'] * self.task['policy_hz'])
        training = self.task.get('training', {})
        for key in ('batch_size', 'replay_buffer_capacity', 'training_starts', 'checkpoint_period'):
            value = training.get(key, getattr(self, key))
            if type(value) is not int or value < 1:
                raise ValueError('Positive integer training option required: ' + key)
            setattr(self, key, value)
        if self.batch_size % 2 or self.training_starts >= self.replay_buffer_capacity:
            raise ValueError('Use even batches and training_starts below replay capacity')
        self.encoder_type = training.get('encoder_type', 'resnet-pretrained')
        if self.encoder_type != 'resnet-pretrained':
            raise ValueError('This dual HIL entry validates resnet-pretrained only')
        self.discount = training.get('discount', self.discount)
        if not isinstance(self.discount, (int, float)) or not 0 < self.discount < 1:
            raise ValueError('Training discount must be in (0, 1)')

    def get_environment(self, fake_env=False, save_video=False, classifier=False):
        task = self.task
        if not fake_env and task['backend'] == 'ar5':
            if os.environ.get('LUOSHI_HIL_EXECUTE') != '1':
                raise ValueError('Live actor requires the launcher --execute flag')
            task = load_config(self.config_path, live=True)
        env = DualHILEnv(task, spec_only=fake_env)
        if not fake_env and os.environ.get('LUOSHI_HIL_SCRIPTED') == '1':
            from luoshi_env.controls import ScriptedOperator
            env.keys = ScriptedOperator(env)
        return env
