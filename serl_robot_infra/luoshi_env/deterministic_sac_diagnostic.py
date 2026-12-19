"""Offline zero-sampling-noise ablation, not maximum-entropy SAC.

Retain the BC-compatible parameter tree, but never sample its Gaussian head or
compute its log density. The unused variance head is not an action variance.
Augmentation and training dropout are retained for comparison with SAC.
"""
from functools import partial

import jax
import jax.numpy as jnp

from serl_launcher.agents.continuous.sac import SACAgent


class DeterministicSACDiagnostic(SACAgent):
    def _compute_next_actions(self, batch, rng):
        actions = self.forward_policy(batch['next_observations'], rng=rng).mode()
        # Only a placeholder for the common critic interface; backup_entropy=False.
        assert not self.config['backup_entropy']
        return actions, jnp.zeros(actions.shape[:-1])

    def policy_loss_fn(self, batch, params, rng):
        _, policy_rng, _, critic_rng = jax.random.split(rng, 4)
        actions = self.forward_policy(
            batch['observations'], rng=policy_rng, grad_params=params).mode()
        qs = self.forward_critic(batch['observations'], actions, rng=critic_rng)
        q_loss = -qs.mean()
        weight = self.config.get('bc_actor_weight', 0.)
        info = {'q_loss': q_loss, 'temperature': jnp.asarray(0.),
                'effective_action_std': jnp.asarray(0.)}
        loss = q_loss
        if weight > 0:
            from .actor_regularization import masked_action_mse
            bc_mse = masked_action_mse(actions, batch['actions'], batch['bc_mask'])
            loss = q_loss + weight * bc_mse
            info.update(bc_mse=bc_mse, bc_weighted_loss=weight * bc_mse,
                        bc_weight=jnp.asarray(weight), bc_fraction=batch['bc_mask'].mean())
        return loss, dict(info, actor_loss=loss)

    def temperature_loss_fn(self, batch, params, rng):
        return jnp.asarray(0.), {}

    @partial(jax.jit, static_argnames=('pmap_axis', 'networks_to_update'))
    def update(self, batch, *, pmap_axis=None,
               networks_to_update=frozenset({'actor', 'critic', 'temperature'}), **kwargs):
        updated, metrics = super().update(
            batch, pmap_axis=pmap_axis,
            networks_to_update=networks_to_update - {'temperature'}, **kwargs)
        # Base update advances inactive optimizers; freeze temperature's state too.
        opts = dict(updated.state.opt_states)
        opts['temperature'] = self.state.opt_states['temperature']
        return updated.replace(state=updated.state.replace(opt_states=opts)), metrics

    @partial(jax.jit, static_argnames=('argmax',))
    def sample_actions(self, observations, *, seed=None, argmax=False, **kwargs):
        return self.forward_policy(observations, train=False).mode()
