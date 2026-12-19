"""Optional frozen visual reward; physical termination/success remain authoritative."""

import json
from collections import deque
from pathlib import Path

import gymnasium as gym
import numpy as np


class ClassifierRewardWrapper(gym.Wrapper):
    def __init__(self, env, predict_probability, threshold, model_id, state_history=0,
                 history_period_s=None, history_interpolation='linear', history_source='observations'):
        super().__init__(env)
        if not np.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError('Classifier threshold must be in [0,1]')
        self.predict_probability = predict_probability
        self.threshold = float(threshold)
        self.model_id = model_id
        self._emitted = False
        if state_history < 0:
            raise ValueError('History length must be nonnegative')
        if history_period_s is not None and (not np.isfinite(history_period_s) or history_period_s <= 0 or not state_history):
            raise ValueError('History period requires a positive history length and period')
        self.state_history = state_history
        self.history_period_s = history_period_s
        self.history_interpolation = history_interpolation
        self._history = deque(maxlen=(state_history + 2 if history_period_s else state_history) or 1)
        self._timestamps = deque(maxlen=self._history.maxlen)
        self._controller_history = None
        if history_source == 'controller_1khz':
            from nubelax_sim.reward_history import ControllerStateHistory
            if not np.isclose(env.unwrapped.physics.config['timestep'], .001):
                raise ValueError('Reward model requires 1 kHz measured controller history')
            self._controller_history = ControllerStateHistory()
            env.unwrapped.physics.sensor_callback = self._controller_history.record
        elif history_source != 'observations':
            raise ValueError('Unknown reward state history source')

    def _info(self, observation, info, oracle_reward):
        classifier_observation = observation
        if self.state_history:
            state = np.asarray(observation['state'])[0].copy()
            if self._controller_history is not None:
                self._controller_history.record(state, info['observation_timestamp_ns'])
                states = self._controller_history.sample(self.state_history, self.history_period_s)
            elif self.history_period_s:
                from nubelax_sim.reward_history import resample_state_history
                self._history.append(state)
                self._timestamps.append(info['observation_timestamp_ns'])
                states = resample_state_history(self._history, self._timestamps,
                                                 self.state_history, self.history_period_s,
                                                 self.history_interpolation)
            elif not self._history:
                self._history.extend(state.copy() for _ in range(self.state_history))
                states = np.stack(self._history)
            else:
                self._history.append(state)
                states = np.stack(self._history)
            classifier_observation = dict(observation, state=states)
        probability = float(self.predict_probability(classifier_observation))
        if not np.isfinite(probability) or not 0 <= probability <= 1:
            raise FloatingPointError('Invalid classifier probability')
        info = dict(info, oracle_reward=float(oracle_reward), reward_mode='classifier',
                    classifier_probability=probability, classifier_threshold=self.threshold,
                    classifier_model_id=self.model_id, classifier_predicted_success=probability >= self.threshold)
        info['classifier_oracle_disagreement'] = info['classifier_predicted_success'] != info['succeed']
        return info

    def reset(self, **kwargs):
        if self._controller_history is not None:
            self._controller_history.clear()
        observation, info = self.env.reset(**kwargs)
        self._emitted = False
        self._history.clear()
        self._timestamps.clear()
        return observation, self._info(observation, info, 0.)

    def step(self, action):
        observation, oracle_reward, terminated, truncated, info = self.env.step(action)
        info = self._info(observation, info, oracle_reward)
        reward = float(info['classifier_predicted_success'] and not self._emitted)
        self._emitted |= bool(reward)
        return observation, reward, terminated, truncated, info


def load_classifier_reward(env, run_directory):
    """Missing, incompatible or unqualified checkpoints fail; no oracle fallback."""
    root = Path(run_directory)
    report = json.loads((root / 'report.json').read_text())
    if report['status'] != 'passed' or not report['learned_reward_ready']:
        raise ValueError('Classifier has not passed validation/test precision and recall gates; use explicit oracle mode')
    return _restore_reward_wrapper(env, root, report['selection'])


def load_classifier_for_evaluation(env, run_directory):
    """Evaluate a frozen candidate in MuJoCo; does not qualify it for training."""
    from nubelax_sim.insertion_env import NubelaXSimEnv
    if not isinstance(env.unwrapped, NubelaXSimEnv) or env.unwrapped.spec_only:
        raise ValueError('Candidate evaluation is restricted to the local physics simulator')
    root = Path(run_directory)
    return _restore_reward_wrapper(env, root, json.loads((root/'selection.json').read_text()))


def _restore_reward_wrapper(env, root, selection):
    checkpoint = root / 'checkpoints' / Path(selection['checkpoint']).name
    from serl_launcher.utils.tensorflow_utils import configure_tensorflow_cpu
    configure_tensorflow_cpu()
    import jax
    from serl_launcher.networks.reward_classifier import create_classifier
    from serl_launcher.utils.offline_training import restore_snapshot, sha256
    if sha256(checkpoint / 'state.msgpack') != selection['state_sha256']:
        raise ValueError('Classifier checkpoint differs from the threshold calibration model')
    metadata = json.loads((checkpoint / 'metadata.json').read_text())
    if metadata['config']['kind'] != 'classifier' or metadata['config']['exp_name'] != 'nubelax_sim':
        raise ValueError('Incompatible classifier experiment')
    if (metadata['config']['schema'] != env.unwrapped.schema_id or
            metadata['config']['task_version'] != env.unwrapped.config['version'] or
            metadata['config']['task_config_sha256'] != env.unwrapped.config_sha256 or
            metadata['config']['model_source_sha256'] != sha256(Path(__file__).parent / 'assets/source.json')):
        raise ValueError('Classifier task/schema/camera-control configuration differs from environment')
    image_keys = metadata['config']['image_keys']
    sample = {k: np.zeros(env.observation_space[k].shape, np.uint8) for k in image_keys}
    state_history = metadata['config'].get('state_history', 0)
    proprioception = metadata['config'].get('proprioception')
    period = metadata['config'].get('history_period_s')
    interpolation = metadata['config'].get('history_interpolation', 'linear')
    history_source = metadata['config'].get('history_source', 'observations')
    if state_history:
        expected_version = 'rgb-proprio-time-history-v2' if period else 'rgb-proprio-history-v1'
        if period and interpolation == 'hermite':
            expected_version = 'rgb-proprio-time-history-v3'
        if history_source == 'controller_1khz':
            expected_version = 'rgb-proprio-controller-history-v4'
        if metadata['config'].get('input_version') != expected_version or proprioception is None:
            raise ValueError('Incompatible classifier history configuration')
        sample['state'] = np.zeros((state_history, 19), np.float32)
    template = create_classifier(jax.random.PRNGKey(0), sample, image_keys,
                                 proprioception=proprioception,
                                 dropout_rate=metadata['config'].get('classifier_dropout', .1),
                                 learning_rate=metadata['config'].get('learning_rate', 1e-4),
                                 decay_steps=metadata['config'].get('decay_steps', 0))
    state, _ = restore_snapshot(checkpoint, template)
    predict = jax.jit(lambda observation: jax.nn.sigmoid(
        state.apply_fn({'params': state.params}, observation, train=False)).reshape(()))
    return ClassifierRewardWrapper(env, predict, selection['threshold'], selection['state_sha256'],
                                   state_history=state_history, history_period_s=period,
                                   history_interpolation=interpolation, history_source=history_source)
