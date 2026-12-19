"""Full held-out frame evaluation; target-network Q is not a Bellman target."""
from pathlib import Path
import csv
import json

import jax
import numpy as np

from .model_inputs import transform_observation
from usb_insertion.recording import atomic_json


@jax.jit
def predict(core, observations, recorded, alternative):
    def q(actions, params):
        return core.forward_critic(observations, actions, rng=None,
                                   grad_params=params, train=False)
    return (q(recorded, core.state.params), q(alternative, core.state.params),
            q(recorded, core.state.target_params), q(alternative, core.state.target_params),
            core.forward_policy(observations, train=False).mode())


def evaluate_frames(model, rows, alternative, batch_size=32):
    """Retain every row in supplied frozen validation view and original step IDs."""
    actions = np.stack([r['actions'] for r in rows])
    alternative = np.asarray(alternative, np.float32)
    if alternative.shape != actions.shape[1:] or not np.isfinite(alternative).all() or np.any(abs(alternative)>1):
        raise ValueError('Alternative must be one normalized action in [-1,1]')
    parts = [[] for _ in range(5)]
    for start in range(0, len(rows), batch_size):
        ids = np.minimum(np.arange(start, start+batch_size), len(rows)-1)
        obs = {k: np.stack([rows[i]['observations'][k] for i in ids])
               for k in ('state', *model.image_keys)}
        obs = transform_observation(obs, model.inputs, model.image_keys)
        outputs = predict(model.agent, obs, actions[ids], np.broadcast_to(alternative, actions[ids].shape))
        count = min(batch_size, len(rows)-start)
        for i, v in enumerate(outputs):
            parts[i].append(np.asarray(v)[..., :count] if i < 4 else np.asarray(v)[:count])
    result = {k: np.concatenate(parts[i], axis=1 if i<4 else 0) for i,k in enumerate(
        ('online_demo', 'online_large', 'target_demo', 'target_large', 'actor_actions'))}
    result.update(demo_actions=actions, large_action=alternative,
                  online_gap=result['online_demo'].mean(0)-result['online_large'].mean(0),
                  target_gap=result['target_demo'].mean(0)-result['target_large'].mean(0),
                  actor_mse=np.mean((result['actor_actions']-actions)**2, axis=-1))
    if any(not np.isfinite(v).all() for v in result.values()):
        raise FloatingPointError('Nonfinite framewise evaluation')
    return result


def save_framewise(output, rows, values, metadata):
    if any(not np.isfinite(v).all() for v in values.values()):
        raise FloatingPointError('Cannot publish nonfinite framewise metrics')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output/'framewise.npz', **values)
    boundaries = [i for i in range(1,len(rows)) if rows[i]['infos']['episode_id'] != rows[i-1]['infos']['episode_id']]
    summaries = {}
    for key, title, ylabel in (
            ('online_gap','Online critic: Q(demo) - Q(large)','Mean Q1/Q2 difference'),
            ('target_gap','Target NETWORK: Qbar(demo) - Qbar(large), not TD target y','Mean target Q1/Q2 difference'),
            ('actor_mse','Actor deterministic output vs recorded demonstration','Per-frame MSE across action axes'),
            ('actor_nll','Actor likelihood of recorded demonstration (evaluation mode)','Negative log density, summed over action axes')):
        if key not in values:
            continue
        y=values[key];fig,ax=plt.subplots(figsize=(15,4),constrained_layout=True)
        ax.plot(np.arange(len(rows)),y,linewidth=.65)
        if key in ('online_gap','target_gap'):ax.axhline(0,color='red',linestyle='--',linewidth=.7)
        for b in boundaries:ax.axvline(b,color='gray',alpha=.25,linewidth=.6)
        ax.set(title=title,xlabel='Validation frame index (episodes concatenated; original step IDs in CSV)',ylabel=ylabel)
        ax.grid(alpha=.2);fig.savefig(output/(key+'.png'),dpi=150);plt.close(fig)
        summaries[key]=dict(mean=float(y.mean()),minimum=float(y.min()),maximum=float(y.max()),
                            positive_fraction=float((y>0).mean()),above_1e_minus4_fraction=float((y>1e-4).mean()))
    with (output/'frames.csv').open('w') as f:
        writer=csv.writer(f);writer.writerow(['index','episode','step','terminal','online_gap','target_network_gap','actor_mse','actor_nll'])
        for i,r in enumerate(rows):writer.writerow([i,r['infos']['episode_id'],r['infos']['step'],bool(r['dones']),
                                                    values['online_gap'][i] if 'online_gap' in values else '',
                                                    values['target_gap'][i] if 'target_gap' in values else '',values['actor_mse'][i],values['actor_nll'][i] if 'actor_nll' in values else ''])
    report=dict(metadata,frames=len(rows),episode_boundaries=boundaries,metrics=summaries,
                aggregation='arithmetic mean of the two heads, both networks',
                target_definition='Q_target(s,a), NOT r+gamma*mask*min(Q_target(s_next,a_next))',
                limitation='Single alternative-action ordering is not a true-return measurement or global critic validation.')
    atomic_json(output/'report.json', report)
    (output/'index.html').write_text('<!doctype html><meta charset="utf-8"><h1>逐帧验证</h1>'
        '<p>灰线分隔回合；Q差为示教减构造大动作。目标网络Q不等于TD目标。横轴为冻结验证视图的全部帧。</p>'+
        ''.join(f'<img style="max-width:100%" src="{k}.png">' for k in ('online_gap','target_gap','actor_mse','actor_nll') if k in values)+
        '<a href="frames.csv">原始回合和步号</a> · <a href="report.json">定义和统计</a>')
    return report


def record_checkpoint_metrics(model, rows, checkpoint, output):
    """Full validation sidecar for new BC/SAC checkpoints; never trains or opens hardware."""
    from .episodes import file_hash
    checkpoint = Path(checkpoint)
    metadata = json.loads((checkpoint/'metadata.json').read_text())
    alternative = [0,0,-1,0,0,0]
    if not rows or np.asarray(rows[0]['actions']).shape != (6,):
        return None  # This diagnostic is defined for the six-axis insertion task only.
    if metadata['model']['kind'] == 'sac':
        values = evaluate_frames(model, rows, alternative)
    else:
        outputs = []
        keys = tuple(rows[0]['observations'])
        for start in range(0,len(rows),32):
            part = rows[start:start+32]; count=len(part);part += [part[-1]]*(32-count)
            obs = {key:np.stack([r['observations'][key] for r in part]) for key in keys}
            outputs.append(np.asarray(model.sample_actions(obs,argmax=True))[:count])
        predicted=np.concatenate(outputs);actual=np.stack([r['actions'] for r in rows])
        values=dict(actor_actions=predicted,demo_actions=actual,actor_mse=np.mean((predicted-actual)**2,axis=-1))
    return save_framewise(output, rows, values, dict(checkpoint=str(checkpoint.resolve()),
        checkpoint_sha256=file_hash(checkpoint/'state.msgpack'),large_action=alternative,
        policy=metadata['model']['kind'],validation_scope='all supplied validation rows, frozen training split',
        hardware_used=False))
