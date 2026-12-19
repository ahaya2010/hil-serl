"""SAC with a constant entropy coefficient and optional mean-action BC."""
from functools import partial

import jax
import jax.numpy as jnp

from .stochastic_bc_sac import StochasticBCSAC


class FixedTemperatureSAC(StochasticBCSAC):
    def forward_temperature(self, *, grad_params=None):
        return jnp.asarray(self.config['fixed_temperature'])

    @partial(jax.jit, static_argnames=('pmap_axis', 'networks_to_update'))
    def update(self, batch, *, pmap_axis=None,
               networks_to_update=frozenset({'actor', 'critic', 'temperature'}), **kwargs):
        updated, metrics = super().update(batch, pmap_axis=pmap_axis,
            networks_to_update=networks_to_update - {'temperature'}, **kwargs)
        opts = dict(updated.state.opt_states)
        opts['temperature'] = self.state.opt_states['temperature']
        return updated.replace(state=updated.state.replace(opt_states=opts)), metrics
