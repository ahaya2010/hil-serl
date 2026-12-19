"""Per-transition action likelihood, using the same bounded labels as NLL BC."""
import jax
import jax.numpy as jnp
import numpy as np
from .model_inputs import transform_observation


def action_nll(distribution, actions):
    # Preserve the training convention at the exact +/-1 boundary.
    return -distribution.log_prob(jnp.clip(actions, -1 + 1e-6, 1 - 1e-6))


@jax.jit
def predict_likelihood(core, observations, actions):
    distribution = core.state.apply_fn({'params': core.state.params},
                                        observations, name='actor', train=False)
    return action_nll(distribution, actions), distribution.distribution.stddev()


def evaluate_likelihood(model, rows, batch_size=32):
    nll, std = [], []
    for start in range(0, len(rows), batch_size):
        part = rows[start:start + batch_size]
        count = len(part)
        padded = part + [part[-1]] * (batch_size - count)
        obs = {key: np.stack([row['observations'][key] for row in padded])
               for key in ('state', *model.image_keys)}
        obs = transform_observation(obs, model.inputs, model.image_keys)
        values, scales = predict_likelihood(model.agent, obs,
                                            np.stack([row['actions'] for row in padded]))
        nll.extend(np.asarray(values)[:count])
        std.extend(np.asarray(scales)[:count])
    result = dict(actor_nll=np.asarray(nll), actor_std=np.asarray(std))
    if not all(np.isfinite(value).all() for value in result.values()):
        raise FloatingPointError('Nonfinite action likelihood')
    return result
