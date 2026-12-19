"""Versioned fresh-run defaults; old checkpoint metadata remains authoritative."""

BC_PROFILE = 'bc-nll-512-v1'
SAC_PROFILE = 'shared-sac-v2'
BATCH_SIZE = 256
CTA_RATIO = 2
LEARNING_RATE = 3e-4
DISCOUNT = .98


def configure_new_bc(model):
    return dict(model, training_profile=BC_PROFILE, loss='nll',
                hidden_dims=[512, 512, 512], dropout_rate=.25,
                tanh_squash_distribution=True, learning_rate=LEARNING_RATE)


def learner_update(agent, make_batch, *, cta_ratio=CTA_RATIO, critic_only=False):
    """Fresh 50:50 batch per update; last update includes Actor and Temperature.

    One call is one learner step, comprising `cta_ratio` optimizer steps.
    Warmup explicitly performs one critic-only optimizer step.
    """
    if type(cta_ratio) is not int or cta_ratio < 1:
        raise ValueError('cta_ratio must be a positive integer')
    count = 1 if critic_only else cta_ratio
    metrics = {}
    for index in range(count):
        networks = (frozenset({'critic'}) if critic_only or index < count - 1
                    else frozenset({'critic', 'actor', 'temperature'}))
        agent, current = agent.update(make_batch(), networks_to_update=networks)
        if index < count - 1:
            metrics['critic_only_loss'] = current.get('critic', current).get('critic_loss', 0.)
        metrics.update(current)
    core = getattr(agent, 'agent', agent)
    fixed_temperature = getattr(core, 'config', {}).get('fixed_temperature') is not None
    metrics.update(critic_updates=count, actor_updates=int(not critic_only),
                   temperature_updates=int(not critic_only and not fixed_temperature))
    return agent, metrics
