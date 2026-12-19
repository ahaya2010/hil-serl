"""Live FR3 and offline synthetic plumbing share one task/data/model contract."""

import os

from experiments.config import DefaultTrainingConfig
from usb_insertion.hil_contract import CAMERAS, load_config
from usb_insertion.hil_env import PreheldHILEnv


class TrainConfig(DefaultTrainingConfig):
    image_keys = list(CAMERAS)
    classifier_keys = []
    setup_mode = 'single-arm-fixed-gripper'
    random_steps = 0
    batch_size = 64
    replay_buffer_capacity = 50000
    training_starts = 100
    checkpoint_period = 500
    buffer_period = 0  # Durable raw journal every step; network/pickle I/O at episode end.
    wait_for_actor = True
    precompile_learner = True

    def __init__(self):
        path = os.environ.get('HIL_PREHELD_CONFIG')
        if not path:
            raise ValueError('Use scripts/hil_preheld.py or set HIL_PREHELD_CONFIG')
        draft = load_config(path)
        self.task = load_config(path, live=draft['backend']=='fr3')
        self.max_traj_length = round(self.task['max_episode_seconds']*20)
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
            raise ValueError('This HIL entry point validates the resnet-pretrained model path')

    def get_environment(self, fake_env=False, save_video=False, classifier=False):
        # Manual labels supply reward; classifier=True from train_rlpd is intentionally unused.
        if not fake_env and self.task['backend']=='fr3' and os.environ.get('HIL_PREHELD_EXECUTE') != '1':
            raise ValueError('Live actor requires the launcher --execute flag')
        env = PreheldHILEnv(self.task, spec_only=fake_env)
        if not fake_env and os.environ.get('HIL_PREHELD_SCRIPTED') == '1':
            from usb_insertion.hil_controls import ScriptedOperator
            env.keys = ScriptedOperator(env)
        return env
