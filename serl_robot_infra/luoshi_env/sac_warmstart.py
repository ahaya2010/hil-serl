"""Initialize a new online run from a shared critic, without old Adam state."""
from pathlib import Path
import json


def initialize_from_critic(agent, bc, checkpoint, bc_checkpoint, model, contract):
    import jax
    from flax.core import freeze, unfreeze
    from serl_launcher.utils.offline_training import restore_snapshot, tree_equal
    from .episodes import file_hash

    checkpoint, bc_checkpoint = Path(checkpoint), Path(bc_checkpoint)
    meta = json.loads((checkpoint/'metadata.json').read_text())
    settings = meta['training_config']
    if (meta['model'].get('architecture') != 'shared-sac-v2' or meta['contract'] != contract
            or meta['model']['inputs'] != model['inputs']
            or Path(meta['parent']).resolve() != bc_checkpoint.resolve()
            or not settings.get('actor_head_frozen') or not settings.get('temperature_frozen')
            or not settings.get('shared_encoder_updated_by_critic')):
        raise ValueError('Require matching BC parent and critic-only shared-encoder pretraining')
    source, _ = restore_snapshot(checkpoint, agent.state)
    source_actor = unfreeze(source.params['modules_actor'])
    bc_actor = unfreeze(bc.state.params['modules_actor'])
    if not tree_equal({k:v for k,v in source_actor.items() if k != 'encoder'},
                      {k:v for k,v in bc_actor.items() if k != 'encoder'}):
        raise ValueError('Pretrained critic actor heads differ from BC')
    params, targets = unfreeze(agent.state.params), unfreeze(agent.state.target_params)
    for name in ('modules_actor', 'modules_critic'):
        params[name] = unfreeze(source.params[name])
        targets[name] = unfreeze(source.target_params[name])
    # Preserve the new temperature initialization; rebuild optimizers with new LRs.
    params, targets = jax.device_put(freeze(params)), jax.device_put(freeze(targets))
    state = agent.state.replace(params=params, target_params=targets,
        opt_states=jax.tree_util.tree_map(lambda tx: tx.init(params), agent.state.txs,
                                        is_leaf=lambda x: hasattr(x, 'init')))
    provenance = dict(checkpoint=str(checkpoint.resolve()), step=meta['step'],
        state_sha256=file_hash(checkpoint/'state.msgpack'),
        shared_encoder='pretrained_critic', actor_heads='BC; equality verified',
        target_network='pretrained_critic', optimizers='fresh', temperature='fresh',
        source_diagnostic_only=meta.get('diagnostic_only'), physical_performance_validated=False)
    return agent.replace(state=state), provenance
