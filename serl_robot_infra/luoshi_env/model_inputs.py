"""Versioned, train-fitted BC inputs shared by learning and real inference."""
from dataclasses import dataclass
from collections import deque

import numpy as np


def actionable_records(records):
    """Filter dropout holds AFTER building causal history from complete episodes."""
    return [r for r in records if not r['infos'].get('input_recovery_hold')]


def history_augmentation(image_keys):
    """Apply one crop offset to an entire temporal window, avoiding fake motion."""
    import jax
    from serl_launcher.vision.data_augmentations import random_crop

    def augment(batch, rng):
        result = batch
        for group in ('observations','next_observations'):
            obs = result[group]
            for camera in image_keys:
                rng, key = jax.random.split(rng)
                images = obs[camera]
                keys = jax.random.split(key, images.shape[0])
                values = jax.vmap(lambda frames, k: jax.vmap(
                    lambda frame: random_crop(frame,k,padding=4))(frames))(images,keys)
                obs = obs.copy(add_or_replace={camera:values})
            result = result.copy(add_or_replace={group:obs})
        return result
    return augment


class VisualHistory:
    """Causal RGB-only memory; proprioception is current-frame only."""
    def __init__(self, length, image_keys):
        if type(length) is not int or not 1 <= length <= 32:
            raise ValueError('Visual history must be an integer in 1..32')
        self.length, self.image_keys = length, tuple(image_keys)
        self.frames = deque(maxlen=length)

    def append(self, obs):
        if any(np.asarray(obs[k]).ndim != 4 or obs[k].shape[0] != 1 for k in self.image_keys):
            raise ValueError('History must receive one unbatched raw RGB frame per step')
        self.frames.append(obs)
        frames = [self.frames[0]] * (self.length-len(self.frames)) + list(self.frames)
        return dict(obs, **{k:np.concatenate([f[k] for f in frames],axis=0) for k in self.image_keys})


def history_records(records, length, image_keys):
    """Share read-only temporal windows instead of copying every history frame.

    Next observations remain the actual recorded images, even when they differ
    from the following row's observation. Inference uses VisualHistory unchanged.
    """
    if type(length) is not int or not 1 <= length <= 32:
        raise ValueError('Visual history must be an integer in 1..32')
    if length == 1:
        return records
    groups=[]
    previous=None
    for row in records:
        identity=(row['infos']['episode_id'],row['infos']['step'])
        if previous is None or identity[0] != previous[0]:
            if identity[1] != row['infos'].get('training_start_step', 0):
                raise ValueError('History needs complete episodes beginning at step zero')
            groups.append([])
        elif identity[1] != previous[1]+1:
            raise ValueError('Cannot concatenate discontinuous intervention fragments for history')
        groups[-1].append(row)
        previous=identity
    result=[]
    for group in groups:
        windows={}
        for key in image_keys:
            frames=[row['observations'][key] for row in group]
            last=group[-1]['next_observations'][key]
            if any(np.asarray(frame).ndim != 4 or frame.shape[0] != 1
                   for frame in [*frames,last]):
                raise ValueError('History must receive one unbatched raw RGB frame per step')
            video=np.concatenate([frames[0]]*(length-1)+frames+[last],axis=0)
            windows[key]=np.moveaxis(np.lib.stride_tricks.sliding_window_view(
                video,length,axis=0),-1,1)
        for index,row in enumerate(group):
            obs=dict(row['observations'],**{key:windows[key][index] for key in image_keys})
            nxt=dict(row['next_observations'])
            for key in image_keys:
                candidate=windows[key][index+1]
                actual=row['next_observations'][key]
                nxt[key]=(candidate if np.array_equal(candidate[-1:],actual)
                          else np.concatenate([obs[key][1:],actual],axis=0))
            result.append(dict(row,observations=obs,next_observations=nxt))
    return result


def state_indices(state_size, mode):
    if state_size % 23 or mode not in ('full', 'no-dq'):
        raise ValueError('Expected 23 state values per arm and full/no-dq mode')
    return [arm * 23 + i for arm in range(state_size // 23)
            for i in range(23) if mode == 'full' or not 7 <= i < 14]


def fit_inputs(records, mode='no-dq', vision='both', visual_history=1):
    if not records or vision not in ('both', 'none'):
        raise ValueError('Need training rows and a supported vision mode')
    states = np.stack([r['observations']['state'] for r in records]).astype(np.float64)
    size = states.shape[-1]
    indices = state_indices(size, mode)
    features = states[..., indices].reshape(-1, len(indices))
    if not np.isfinite(features).all():
        raise ValueError('Nonfinite training state')
    floors = np.tile([.01]*7 + [.02]*7 + [.001]*3 + [.01]*6, size // 23)[indices]
    return dict(version='luoshi-bc-input-v1', raw_state_size=size, state_mode=mode,
                state_indices=indices, mean=features.mean(0).tolist(),
                scale=np.maximum(features.std(0), floors).tolist(), vision=vision,
                visual_history=visual_history,
                fitted_transitions=len(records), fit_source='training observations only')


def transform_observation(observation, config, image_keys):
    # Excluded cameras never enter the model/JAX input tree. Recording stays intact.
    observation = {key: observation[key] for key in ('state', *image_keys)}
    if config is None:
        return observation
    if config.get('version') != 'luoshi-bc-input-v1':
        raise ValueError('Unknown model input version')
    indices = state_indices(config['raw_state_size'], config['state_mode'])
    if config['state_indices'] != indices or config['vision'] not in ('both', 'none'):
        raise ValueError('Invalid model input selection')
    mean, scale = np.asarray(config['mean'], np.float32), np.asarray(config['scale'], np.float32)
    if (mean.shape != (len(indices),) or scale.shape != mean.shape
            or not np.isfinite(mean).all() or not np.isfinite(scale).all() or np.any(scale <= 0)):
        raise ValueError('Invalid model input normalization')
    state = np.asarray(observation['state'], np.float32)
    if state.shape[-1] != config['raw_state_size'] or not np.isfinite(state).all():
        raise ValueError('Observation differs from model raw state contract')
    result = dict(observation)
    result['state'] = (state[..., indices] - mean) / scale
    if config['vision'] == 'none':
        for name in image_keys:
            result[name] = np.zeros_like(observation[name])
    return result


@dataclass(frozen=True)
class InputAgent:
    """Keep raw replay/robot contracts intact; transform at the model boundary."""
    agent: object
    inputs: dict
    image_keys: tuple

    @property
    def state(self):
        return self.agent.state

    @property
    def config(self):
        return self.agent.config

    def replace(self, **kwargs):
        return InputAgent(self.agent.replace(**kwargs), self.inputs, self.image_keys)

    def sample_actions(self, observations, **kwargs):
        return self.agent.sample_actions(
            transform_observation(observations, self.inputs, self.image_keys), **kwargs)

    def update(self, batch, **kwargs):
        from flax.core import freeze
        transformed = dict(batch)
        for key in ('observations', 'next_observations'):
            transformed[key] = transform_observation(batch[key], self.inputs, self.image_keys)
        if 'bc_observations' in batch:
            transformed['bc_observations'] = transform_observation(
                batch['bc_observations'], self.inputs, self.image_keys)
        agent, metrics = self.agent.update(freeze(transformed), **kwargs)
        return InputAgent(agent, self.inputs, self.image_keys), metrics
