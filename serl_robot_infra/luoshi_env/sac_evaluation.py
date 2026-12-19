"""Fixed terminal diagnostics, independent of the training sampling distribution."""
import numpy as np


def terminal_records(pools):
    groups = {}
    for split, names in (('train', ('human', 'online')),
                         ('validation', ('validation', 'online_validation'))):
        seen = set()
        for name in names:
            for row in pools[name]:
                key = (row['infos']['episode_id'], row['infos']['step'])
                if not row['dones'] or key in seen:
                    continue
                seen.add(key)
                if row['masks'] != 0 or row['rewards'] not in (0., 1.):
                    raise ValueError('Terminal diagnostics require 0/1 reward and zero bootstrap mask')
                outcome = 'success' if row['rewards'] else 'failure'
                groups.setdefault(split + '_' + outcome, []).append(row)
    return groups


def make_terminal_evaluator(pools, batch_size=16):
    import jax
    import jax.numpy as jnp
    from .learning import batch
    from .model_inputs import transform_observation
    groups = terminal_records(pools)

    @jax.jit
    def forward(core, observations, actions):
        return core.forward_critic(observations, actions, None, train=False)

    def evaluate(agent):
        result = {}
        for name, rows in groups.items():
            predictions = []
            for offset in range(0, len(rows), batch_size):
                chunk = rows[offset:offset + batch_size]
                data = batch(chunk + [chunk[-1]] * (batch_size - len(chunk)))
                obs = transform_observation(data['observations'], agent.inputs, agent.image_keys)
                predictions.append(np.asarray(forward(agent.agent, obs, jnp.asarray(data['actions'])))[:, :len(chunk)])
            q = np.concatenate(predictions, axis=1)
            target = np.asarray([row['rewards'] for row in rows])
            result[name] = dict(transitions=len(rows), q_mean=float(q.mean()),
                target_mean=float(target.mean()), td_mse=float(np.mean((q-target[None])**2)),
                q_min=float(q.min()), q_max=float(q.max()), fraction_above_one=float((q>1).mean()))
        return result
    return evaluate
