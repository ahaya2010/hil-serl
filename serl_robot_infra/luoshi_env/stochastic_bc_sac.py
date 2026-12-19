"""SAC with soft BC on its deterministic output, not on random samples."""
import jax
import jax.numpy as jnp

from serl_launcher.agents.continuous.sac import SACAgent
from .actor_regularization import masked_action_mse


class StochasticBCSAC(SACAgent):
    def policy_loss_fn(self, batch, params, rng):
        sac_loss, info = super().policy_loss_fn(batch, params, rng)
        weight = self.config.get('bc_actor_weight', 0.)
        if weight == 0:
            return sac_loss, info
        # Reuse the base policy dropout key. Independent reference observations
        # may be supplied without changing the critic's replay sampling.
        _, policy_rng, _, _ = jax.random.split(rng, 4)
        observations = batch.get('bc_observations', batch['observations'])
        if 'bc_observations' in batch and self.config.get('augmentation_function'):
            reference = {'observations': observations, 'next_observations': observations}
            from flax.core import freeze
            reference = self.config['augmentation_function'](
                freeze(reference), jax.random.fold_in(rng, 17))
            observations = reference['observations']
        dist = self.forward_policy(observations, rng=policy_rng, grad_params=params)
        # tanh(loc): deterministic output, not E[tanh(u)]. No direct BC
        # gradient to the variance head; shared features can still affect std.
        mse = masked_action_mse(dist.mode(), batch.get('bc_actions', batch['actions']),
                                batch['bc_mask'])
        loss = sac_loss + weight * mse
        return loss, dict(info, actor_loss=loss, sac_actor_loss=sac_loss,
                         bc_mse=mse, bc_weighted_loss=weight * mse,
                         bc_weight=jnp.asarray(weight), bc_fraction=batch['bc_mask'].mean(),
                         gaussian_std_mean=dist.distribution.stddev().mean())
