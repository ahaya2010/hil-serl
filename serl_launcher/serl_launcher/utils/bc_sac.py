"""Small-CNN BC to SAC transfer with independent critic features.

The actor retains the BC state transform, MLP and mean head. Only the unused
MSE-BC variance head is reset. The optional anchor uses a frozen BC teacher on
full successful training trajectories; interventions enter the SAC replay.
"""

import copy
from functools import partial

from flax.core import freeze, unfreeze
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np

from serl_launcher.agents.continuous.sac import SACAgent
from serl_launcher.common.encoding import EncodingWrapper
from serl_launcher.networks.actor_critic_nets import Critic, Policy, ensemblize
from serl_launcher.networks.lagrange import GeqLagrangeMultiplier
from serl_launcher.networks.mlp import MLP
from serl_launcher.utils.proprioception import proprioception_parameters
from serl_launcher.vision.small_cnn import SmallSpatialEncoder


class BCInitializedSAC(SACAgent):
    def policy_loss_fn(self, batch, params, rng):
        loss, info = super().policy_loss_fn(batch, params, rng)
        if self.config['bc_anchor_weight']:
            prediction = self.forward_policy(batch['bc_observations'],
                grad_params=params, train=False).mode()
            anchor = jnp.mean(jnp.square(prediction - batch['bc_actions']))
            loss = loss + self.config['bc_anchor_weight'] * anchor
            info = dict(info, bc_anchor_mse=anchor, total_actor_loss=loss)
        return loss, info


def make_bc_initialized_sac(bc_agent, bc_config, sample_obs, *, seed=43,
                           actor_lr=3e-6, critic_lr=3e-4, initial_std=.02,
                           bc_anchor_weight=100.):
    if (bc_config['encoder_type'] != 'small-cnn' or bc_config['dropout_rate'] != 0
            or bc_config['image_augmentation'] or not bc_config.get('proprioception')):
        raise ValueError('Require normalized small-CNN BC without dropout/crops')
    if not 0 < initial_std < .1:
        raise ValueError('Exploration std must lie in (0, .1)')
    keys = tuple(bc_config['image_keys'])
    mean, scale = proprioception_parameters(bc_config['proprioception'])
    action_dim = int(bc_agent.state.params['modules_actor']['Dense_0']['bias'].shape[0])
    if action_dim < 1 or bc_config.get('action_dim', action_dim) != action_dim:
        raise ValueError('BC action dimension differs from configuration')

    def encoder():
        # Distinct module instances prevent critic gradients from modifying BC.
        return EncodingWrapper(
            {k: SmallSpatialEncoder(name=f'encoder_{k}') for k in keys},
            use_proprio=True, enable_stacking=True, image_keys=keys,
            proprio_mean=mean, proprio_scale=scale)

    actor = Policy(encoder(), MLP(hidden_dims=[512, 512, 512], activations=nn.tanh,
        use_layer_norm=True, activate_final=True, dropout_rate=0.), action_dim=action_dim,
        std_parameterization='exp', std_min=.005, std_max=.05,
        tanh_squash_distribution=True, mean_in_action_space=True)
    critic_network = ensemblize(partial(MLP, hidden_dims=[256, 256], activations=nn.tanh,
                                       use_layer_norm=True, activate_final=True), 2)()
    agent = BCInitializedSAC.create(jax.random.PRNGKey(seed), sample_obs,
        np.zeros(action_dim, np.float32), actor_def=actor,
        critic_def=Critic(encoder(), critic_network),
        temperature_def=GeqLagrangeMultiplier(init_value=1e-4),
        actor_optimizer_kwargs=dict(learning_rate=actor_lr, clip_grad_norm=1.),
        critic_optimizer_kwargs=dict(learning_rate=critic_lr, clip_grad_norm=10.),
        temperature_optimizer_kwargs=dict(learning_rate=1e-5),
        discount=.97, target_entropy=-2.5 * action_dim, image_keys=keys,
        backup_entropy=False, bc_anchor_weight=bc_anchor_weight)
    params = unfreeze(agent.state.params)
    source = unfreeze(bc_agent.state.params)['modules_actor']
    if jax.tree_util.tree_structure(source) != jax.tree_util.tree_structure(params['modules_actor']):
        raise ValueError('Actor parameter tree differs from BC')
    for old, new in zip(jax.tree_util.tree_leaves(source),
                        jax.tree_util.tree_leaves(params['modules_actor'])):
        if old.shape != new.shape or old.dtype != new.dtype:
            raise ValueError('Actor parameter shape/dtype differs from BC')
    params['modules_actor'] = copy.deepcopy(source)
    params['modules_actor']['Dense_1'] = dict(
        kernel=jnp.zeros_like(source['Dense_1']['kernel']),
        bias=jnp.full_like(source['Dense_1']['bias'], np.log(initial_std)))
    params['modules_critic']['encoder'] = copy.deepcopy(source['encoder'])
    # Match the fresh model's pytree container type; initialize fresh optimizers.
    if isinstance(agent.state.params, type(freeze({}))):
        params = freeze(params)
    params = jax.device_put(params)
    state = agent.state.replace(params=params, target_params=params,
        opt_states=jax.tree_util.tree_map(lambda tx: tx.init(params), agent.state.txs,
            is_leaf=lambda x: hasattr(x, 'init')))
    return agent.replace(state=state)
