"""BC-compatible pixel SAC using the repository's SAC losses and optimizers.

Robot contracts stay raw; normalization/history are shared with BC inference.
Legacy checkpoints retain independent encoders; shared-sac-v2 shares one encoder.
"""
import copy
import math
from functools import partial

import numpy as np


def create_sac(task, model):
    import flax.linen as nn
    import jax
    from serl_launcher.agents.continuous.sac import SACAgent
    from serl_launcher.common.encoding import EncodingWrapper
    from serl_launcher.networks.actor_critic_nets import Critic, Policy, ensemblize
    from serl_launcher.networks.lagrange import GeqLagrangeMultiplier
    from serl_launcher.networks.mlp import MLP
    from serl_launcher.vision.resnet_v1 import PreTrainedResNetEncoder, resnetv1_configs
    from .model_inputs import InputAgent, VisualHistory, history_augmentation, transform_observation
    from .policies import sample_observation

    from .model_cameras import policy_image_keys
    keys = policy_image_keys(task, model)
    inputs = model['inputs']
    settings = model['sac']
    bc_weight = float(settings.get('bc_actor_weight', 0.))
    if not math.isfinite(bc_weight) or bc_weight < 0:
        raise ValueError('BC actor weight must be finite and nonnegative')
    std_max = float(settings.get('std_max', 5.0))
    if not math.isfinite(std_max) or std_max < 1e-5:
        raise ValueError('SAC std_max must be finite and >= std_min (1e-5)')
    fixed_std = settings.get('fixed_std')
    std_min = 1e-5
    if fixed_std is not None:
        fixed_std = float(fixed_std)
        if not math.isfinite(fixed_std) or not 1e-5 <= fixed_std <= std_max:
            raise ValueError('SAC fixed_std must be finite and between 1e-5 and std_max')
        # Equal clipping bounds keep the effective sigma constant while retaining
        # the BC variance-head parameter tree for critic warm-start compatibility.
        std_min = std_max = fixed_std
    history = inputs.get('visual_history', 1)
    observation = transform_observation(VisualHistory(history, keys).append(
        sample_observation(task)), inputs, keys)

    def encoder():
        backbone = resnetv1_configs['resnetv1-10-frozen'](pre_pooling=True,
            freeze_backbone=not settings.get('train_resnet', False),
            name='pretrained_encoder')
        encoders = {key: PreTrainedResNetEncoder(pooling_method='spatial_learned_embeddings',
            num_spatial_blocks=8, bottleneck_dim=256, pretrained_encoder=backbone,
            name='encoder_'+key) for key in keys}
        return EncodingWrapper(encoder=encoders, use_proprio=True, enable_stacking=True,
                               image_keys=keys, framewise_history=history>1)

    shared = model.get('architecture') == 'shared-sac-v2'
    actor_encoder = encoder()
    actor = Policy(actor_encoder, MLP(hidden_dims=settings.get('actor_hidden_dims',[256,256]), activations=nn.tanh,
        use_layer_norm=True, dropout_rate=0. if shared else .1, activate_final=True),
        action_dim=task['action_shape'][0], tanh_squash_distribution=True,
        std_parameterization='exp', std_min=std_min, std_max=std_max)
    critic = Critic(actor_encoder if shared else encoder(), ensemblize(partial(MLP,hidden_dims=[256,256],
        activations=nn.tanh,use_layer_norm=True,activate_final=True),2)())
    agent_class = SACAgent
    if settings.get('deterministic_ablation', False):
        from .deterministic_sac_diagnostic import DeterministicSACDiagnostic
        agent_class = DeterministicSACDiagnostic
    elif bc_weight > 0:
        from .stochastic_bc_sac import StochasticBCSAC
        agent_class = StochasticBCSAC
    fixed_temperature = settings.get('fixed_temperature')
    if fixed_temperature is not None:
        if not math.isfinite(fixed_temperature) or fixed_temperature < 0 or settings.get('deterministic_ablation'):
            raise ValueError('Invalid fixed temperature or incompatible deterministic mode')
        from .fixed_temperature_sac import FixedTemperatureSAC
        agent_class = FixedTemperatureSAC
    agent = agent_class.create(jax.random.PRNGKey(model['seed']), observation,
        np.zeros(task['action_shape'],np.float32),actor_def=actor,critic_def=critic,
        temperature_def=GeqLagrangeMultiplier(init_value=settings['temperature_init']),
        actor_optimizer_kwargs=dict(learning_rate=settings['actor_lr']),
        critic_optimizer_kwargs=dict(learning_rate=settings['critic_lr']),
        temperature_optimizer_kwargs=dict(learning_rate=settings['temperature_lr']),
        discount=settings['discount'],soft_target_update_rate=settings['tau'],
        target_entropy=settings['target_entropy'],backup_entropy=False,
        image_keys=keys,augmentation_function=history_augmentation(keys),
        bc_actor_weight=float(settings.get('bc_actor_weight', 0.)),
        fixed_temperature=fixed_temperature,
        strict_optimizer_selection=settings.get('strict_optimizer_selection', shared))
    return InputAgent(agent,inputs,keys)


def initialize_from_bc(sac, bc, *, initial_std=.05):
    """Copy compatible BC parameters, optionally resetting exploration variance.

    Optimizers, entropy temperature and Q heads are fresh. Pass None to retain
    the variance learned by NLL BC; legacy MSE BC needs an explicit initial std.
    Mean actions are unchanged; no second tanh is applied.
    """
    import jax
    if getattr(sac, 'image_keys', None) != getattr(bc, 'image_keys', None):
        raise ValueError('BC and SAC camera selections differ')
    from flax.core import FrozenDict, freeze, unfreeze
    params = unfreeze(sac.state.params)
    source = unfreeze(bc.state.params)['modules_actor']
    target = params['modules_actor']
    if jax.tree_util.tree_structure(source) != jax.tree_util.tree_structure(target):
        raise ValueError('BC/SAC actor parameter tree differs')
    for old, new in zip(jax.tree_util.tree_leaves(source),jax.tree_util.tree_leaves(target)):
        if old.shape != new.shape or old.dtype != new.dtype:
            raise ValueError('BC/SAC actor parameter shape or dtype differs')
    params['modules_actor'] = copy.deepcopy(source)
    import jax.numpy as jnp
    if initial_std is not None:
        if not np.isfinite(initial_std) or initial_std <= 0:
            raise ValueError('Initial SAC std must be finite and positive')
        params['modules_actor']['Dense_1'] = dict(
            kernel=jnp.zeros_like(source['Dense_1']['kernel']),
            bias=jnp.full_like(source['Dense_1']['bias'],np.log(initial_std)))
    # A shared encoder lives under modules_actor only. Never introduce an
    # unused second encoder subtree when migrating the new NLL BC model.
    if 'encoder' in params['modules_critic']:
        params['modules_critic']['encoder'] = copy.deepcopy(source['encoder'])
    if isinstance(sac.state.params,FrozenDict):
        params = freeze(params)
    params = jax.device_put(params)
    state = sac.state.replace(params=params,target_params=params,
        opt_states=jax.tree_util.tree_map(lambda tx:tx.init(params),sac.state.txs,
                                        is_leaf=lambda x:hasattr(x,'init')))
    return sac.replace(state=state)
