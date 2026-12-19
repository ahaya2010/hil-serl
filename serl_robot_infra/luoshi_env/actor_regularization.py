"""BC supervision on explicitly eligible human actions, never policy labels."""
import jax.numpy as jnp


def masked_action_mse(predictions, recorded_actions, mask):
    """Mean over action axes, then over eligible human transitions only."""
    error = jnp.mean(jnp.square(predictions - recorded_actions), axis=-1)
    return jnp.sum(jnp.where(mask > 0, error, 0.)) / jnp.maximum(jnp.sum(mask > 0), 1)


def human_action_mask(rows, eligible_keys):
    """Keys come from the human training pool; holdout rows are never eligible."""
    return [float(row['infos']['action_source'] == 'human' and
                  (row['infos']['episode_id'], row['infos']['step']) in eligible_keys)
            for row in rows]


def eligible_bc_keys(human_rows, split, source):
    """Only admitted training rows, with an explicit episode outcome filter."""
    if source not in ('demo', 'success-human', 'human-legacy'):
        raise ValueError('Unknown BC source: ' + source)
    episodes = set(split['demo_train'])
    if source == 'success-human':
        episodes.update(e for e in split['online_train']
                        if split['online_outcomes'].get(e) == 'success')
    return {(r['infos']['episode_id'], r['infos']['step']) for r in human_rows
            if r['infos']['action_source'] == 'human' and
            (source == 'human-legacy' or r['infos']['episode_id'] in episodes)}
