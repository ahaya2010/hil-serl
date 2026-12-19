"""Explicit hold or checkpoint inference; never silently substitutes a zero policy."""
import json
import os
from pathlib import Path
import time

import numpy as np

from .episodes import digest
from .model_cameras import policy_image_keys


def sample_observation(task):
    obs = dict(state=np.zeros(task['state_shape'],np.float32))
    obs.update({key:np.zeros(task['image_shape'],np.uint8) for key in task['images']})
    return obs


def create_agent(task, model):
    os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
    from serl_launcher.utils.tensorflow_utils import configure_tensorflow_cpu
    configure_tensorflow_cpu()
    import jax
    from jax import nn
    keys = policy_image_keys(task, model)
    obs,action=sample_observation(task),np.zeros(task['action_shape'],np.float32)
    from .model_inputs import transform_observation, InputAgent, VisualHistory
    inputs = model.get('inputs')
    history_length = (inputs or {}).get('visual_history',1)
    obs = VisualHistory(history_length,keys).append(obs)
    obs = transform_observation(obs, inputs, keys)
    if model['kind']=='bc':
        from serl_launcher.agents.continuous.bc import BCAgent
        from serl_launcher.utils.launcher import make_batch_augmentation_func
        from .model_inputs import history_augmentation
        augmentation = (history_augmentation(keys)
                        if model.get('augmentation') == 'temporal-consistent-crop-v1'
                        else make_batch_augmentation_func(keys))
        agent = BCAgent.create(jax.random.PRNGKey(model['seed']),obs,action,
            encoder_type=model['encoder'],image_keys=keys,use_proprio=True,
            network_kwargs=dict(hidden_dims=model.get('hidden_dims',[256,256]),activations=nn.tanh,
                                use_layer_norm=True,dropout_rate=model.get('dropout_rate',.1)),
            policy_kwargs=dict(tanh_squash_distribution=model.get('tanh_squash_distribution',True),std_parameterization='exp',std_min=1e-5,std_max=5),
            augmentation_function=augmentation,loss=model.get('loss','mse'),
            learning_rate=model.get('learning_rate', 3e-4),framewise_history=history_length>1)
        return InputAgent(agent, inputs, keys) if inputs or model.get('image_keys') else agent
    if model['kind']=='sac':
        if model.get('architecture') in ('bc-initialized-sac-v1', 'shared-sac-v2'):
            from .sac_agent import create_sac
            return create_sac(task, model)
        if inputs:
            raise ValueError('BC input configuration is not yet supported for SAC initialization')
        from serl_launcher.utils.launcher import make_sac_pixel_agent
        agent = make_sac_pixel_agent(model['seed'],obs,action,image_keys=keys,
                                     encoder_type=model['encoder'])
        return InputAgent(agent, inputs, keys) if model.get('image_keys') else agent
    raise ValueError('Unknown model kind')


class HoldPolicy:
    def __init__(self, task, kind='hold'):
        self.task=task
        self.info=dict(kind=kind,version=None)

    def warmup(self):
        pass

    def begin_episode(self):
        pass

    def observe(self, obs):
        pass

    def propose(self, obs):
        if self.info['kind'] != 'hold':
            raise RuntimeError('No policy loaded')
        return np.zeros(self.task['action_shape'],np.float32)


class CheckpointPolicy:
    def __init__(self, path, task, sampling='deterministic', seed=None, *, allow_experimental=False):
        self.path,self.task=Path(path).resolve(),task
        self.metadata=json.loads((self.path/'metadata.json').read_text())
        experimental = (bool(self.metadata.get('experimental_offline'))
                        or bool(self.metadata.get('diagnostic_only'))
                        or self.metadata.get('deployable') is False)
        if experimental and not allow_experimental:
            raise ValueError('This checkpoint is an offline diagnostic or unvalidated experiment; supervised trials require --allow-experimental-policy')
        if self.metadata.get('contract') != task:
            raise ValueError('Checkpoint and configured robot/camera/action contract differ')
        if self.metadata.get('contract_sha256') is None:
            raise ValueError('Checkpoint metadata is missing contract_sha256; repair the checkpoint export without changing its contract')
        if self.metadata['contract_sha256'] != digest(task):
            raise ValueError('Checkpoint contract_sha256 does not match its contract')
        self.info=dict(kind=self.metadata['model']['kind'],version=self.metadata['state_sha256'],
                       checkpoint=str(self.path),step=self.metadata['step'])
        if self.metadata.get('task_objective'):
            self.info['task_objective'] = self.metadata['task_objective']
        if experimental:
            self.info.update(experimental_offline=True, supervised_trial=True,
                             deployable=self.metadata.get('deployable', False))
        if sampling not in ('deterministic','stochastic') or (sampling=='stochastic' and self.info['kind']!='sac'):
            raise ValueError('Stochastic exploration requires a SAC checkpoint')
        self.sampling = sampling
        self.sampling_seed = int(np.random.default_rng().integers(0,2**31)) if seed is None else seed
        if not 0 <= self.sampling_seed < 2**32:
            raise ValueError('Policy seed must be in [0, 2**32)')
        self.info.update(sampling=sampling, sampling_seed=self.sampling_seed)
        self.sampling_key = None
        if self.metadata['model'].get('inputs'):
            inputs=self.metadata['model']['inputs']
            self.info['model_inputs']=dict(state=inputs['state_mode'],vision=inputs['vision'],
                                           image_keys=list(policy_image_keys(task,self.metadata['model'])),
                                           visual_history=inputs.get('visual_history',1))
        self.agent=None
        from .model_inputs import VisualHistory
        self.history_length = self.metadata['model'].get('inputs',{}).get('visual_history',1)
        self.image_keys = policy_image_keys(task,self.metadata['model'])
        self.info['image_keys'] = list(self.image_keys)
        self.history = VisualHistory(self.history_length,self.image_keys)
        self.last_raw = self.current_observation = None

    def observe(self, obs):
        self.current_observation = self.history.append(obs)
        self.last_raw = obs

    def begin_episode(self):
        """Drop causal context, retaining weights, compilation and the RNG stream."""
        self.history.frames.clear()
        self.last_raw = self.current_observation = None

    def warmup(self):
        from serl_launcher.utils.offline_training import restore_snapshot
        agent=create_agent(self.task,self.metadata['model'])
        state,_=restore_snapshot(self.path,agent.state)
        self.agent=agent.replace(state=state)
        self.warmup_loaded()

    def warmup_loaded(self):
        """Warm already loaded/broadcast weights only while hardware is stopped."""
        self.history.frames.clear()
        self.last_raw = self.current_observation = None
        samples=[]
        for _ in range(3):
            began=time.monotonic()
            self.propose(sample_observation(self.task))
            samples.append((time.monotonic()-began)*1000)
        self.warmup_ms=samples
        self.history.frames.clear()
        self.last_raw = self.current_observation = None
        self.sampling_key = None

    def propose(self, obs):
        if self.agent is None:
            raise RuntimeError('Policy must be warmed before robot startup')
        if getattr(self,'history_length',1)>1:
            # Offline evaluation may supply an already reconstructed causal window.
            if all(obs[k].shape[0]==self.history_length for k in self.history.image_keys):
                pass
            else:
                if obs is not self.last_raw:
                    self.observe(obs)
                obs=self.current_observation
        kwargs = dict(argmax=True)
        if getattr(self, 'sampling', 'deterministic') == 'stochastic':
            import jax
            if self.sampling_key is None:
                self.sampling_key = jax.random.PRNGKey(self.sampling_seed)
            self.sampling_key, seed = jax.random.split(self.sampling_key)
            kwargs = dict(argmax=False, seed=seed)
        action=np.asarray(self.agent.sample_actions(dict(obs),**kwargs),dtype=np.float32)
        if action.shape!=tuple(self.task['action_shape']) or not np.isfinite(action).all() or np.any(np.abs(action)>1):
            raise ValueError('Model output violates its normalized action contract')
        return action


def load_policy(kind, checkpoint, task, sampling='deterministic', seed=None, *, allow_experimental=False):
    if kind=='checkpoint':
        if checkpoint is None:
            raise ValueError('A concrete checkpoint directory is required')
        return CheckpointPolicy(checkpoint,task,sampling,seed,allow_experimental=allow_experimental)
    if sampling != 'deterministic':
        raise ValueError('Exploration requires a SAC checkpoint')
    if checkpoint is not None or kind not in ('none','hold'):
        raise ValueError('Use checkpoint policy for checkpoint inference')
    return HoldPolicy(task,kind)
