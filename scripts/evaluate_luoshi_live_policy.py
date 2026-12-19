#!/usr/bin/env python3
"""Evaluate a fetched Actor and saved full SAC checkpoints, without robot IO.

Never combine a live encoder with an older Q head and call it a live Critic.
"""
import argparse
import json
import os
import shutil
from pathlib import Path

os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')

import jax
import numpy as np
from flax import serialization
from flax.core import freeze, unfreeze

from luoshi_env.episodes import file_hash, read_buffers
from luoshi_env.framewise_evaluation import evaluate_frames, save_framewise
from luoshi_env.insertion_task import project_prefix
from luoshi_env.model_inputs import actionable_records, history_records
from luoshi_env.policies import create_agent
from luoshi_env.policy_likelihood import evaluate_likelihood
from luoshi_env.training_ranges import apply_ranges, load_ranges
from serl_launcher.utils.offline_training import restore_snapshot
from usb_insertion.recording import atomic_json


def render_comparison(out, reports):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import html
    fig,axes=plt.subplots(2,2,figsize=(17,9),constrained_layout=True)
    keys=('online_gap','target_gap','actor_mse','actor_nll')
    titles=('Online critic: Q(demo) - Q(large)',
            'Target network: Qbar(demo) - Qbar(large), not TD target',
            'Actor deterministic action MSE vs demonstration',
            'Actor demonstration NLL (sum over six action axes)')
    for r in reports:
        values=np.load(out/r['label']/'framewise.npz')
        for ax,key,title in zip(axes.flat,keys,titles):
            if key in values:
                ax.plot(values[key],linewidth=.65,alpha=.7,label=r['label'])
            ax.set(title=title,xlabel='Frozen validation frame index (3365 frames)')
    for ax,key in zip(axes.flat,keys):
        ax.grid(alpha=.2);ax.legend(fontsize=8)
        if key.endswith('gap'):ax.axhline(0,color='black',linewidth=.6)
        if key=='actor_nll':
            ax.set_yscale('symlog',linthresh=20)
            ax.set_ylabel('NLL (symmetric log scale; all outliers retained)')
    fig.savefig(out/'comparison.png',dpi=140);plt.close(fig)
    rows=''
    for r in reports:
        m=r['metrics'];cells=[r['label'],f'{m["actor_mse"]["mean"]:.6f}',f'{m["actor_nll"]["mean"]:.3f}',
            f'{r["mean_abs_action"]:.5f}',f'{r["std_mean"]:.5f}']
        for key in ('online_gap','target_gap'):
            cells.append(f'{m[key]["mean"]:.5f} / {m[key]["positive_fraction"]:.2%}' if key in m else '未获取完整Critic')
        rows+='<tr>'+''.join('<td>'+html.escape(c)+'</td>' for c in cells)+'</tr>'
    (out/'index.html').write_text('<!doctype html><meta charset="utf-8"><style>body{font:17px sans-serif;margin:25px}td,th{padding:9px;border:1px solid #ddd}table{border-collapse:collapse}img{max-width:100%}</style>'
        '<h1>在线SAC：初始化与发布Actor评估</h1><p>相同10条示教验证回合的全部3365帧。大动作固定为[0,0,-1,0,0,0]。在线只发布Actor；Q曲线仅展示完整保存的checkpoint，具体learner步号见图例和表格，未拼接不同步号的编码器与Q头。</p>'
        '<table><tr><th>版本（learner步）</th><th>动作MSE</th><th>NLL</th><th>平均|动作|</th><th>pre-tanh std</th><th>Online Q差 / 正值占比</th><th>Target Q差 / 正值占比</th></tr>'+rows+'</table>'
        '<p>MSE/NLL越低越接近示教；单个构造动作的Q排序不能代替真实成功率。Actor std为高斯分布tanh前标准差。NLL按六维求和后对帧取均值。</p><img src="comparison.png">'+
        ''.join(f'<p><a href="{r["label"]}/index.html">{r["label"]} 逐帧图及CSV</a></p>' for r in reports)+
        '<p><a href="report.json">参数版本与评估报告</a> · <a href="comparison.json">汇总数值</a></p>')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--checkpoint-steps', type=int, nargs='+', default=[0,500,1000],
                        help='Saved checkpoint directory step numbers (critic updates, twice learner steps)')
    parser.add_argument('--baseline', type=Path,
                        help='Reuse previously evaluated reports with identical frozen validation episode IDs')
    parser.add_argument('--buffers', type=Path, help='Replay directory for offline runs without ready.json')
    parser.add_argument('--skip-live', action='store_true', help='Evaluate only complete saved checkpoints')
    args=parser.parse_args();training=args.training.resolve();out=args.output.resolve()
    meta=json.loads((training/'checkpoints/step_00000000/metadata.json').read_text())
    config=json.loads((training/'training-config.json').read_text())
    manifest_path=Path(config['insertion_manifest'])
    if file_hash(manifest_path)!=meta['insertion_manifest_sha256']:
        raise ValueError('Validation insertion manifest changed')
    manifest=json.loads(manifest_path.read_text())
    buffers=args.buffers
    if buffers is None:
        ready=json.loads((training/'ready.json').read_text());buffers=Path(ready['buffers'])
    split=meta['training_data'];ids=split['demo_validation']
    ranges=load_ranges(buffers,split.get('training_ranges',{}),episode_ids=set(ids))
    rows=[]
    for eid in ids:
        if file_hash(buffers/'commits'/(eid+'.json'))!=split['commit_sha256'][eid]:
            raise ValueError('Validation episode changed: '+eid)
        raw=read_buffers(buffers,episode_ids={eid})['buffer']
        projected=apply_ranges(project_prefix(raw,manifest['episodes'][eid]),ranges)
        rows.extend(actionable_records(history_records(projected,1,meta['model']['image_keys'])))
    if len(rows)!=3365:
        raise ValueError('Expected original 3365-frame validation view')
    model=create_agent(meta['contract'],meta['model'])
    reports=[]
    if args.baseline:
        previous=json.loads((args.baseline/'report.json').read_text())
        if previous['validation_episode_ids'] != ids or previous['frames'] != len(rows):
            raise ValueError('Baseline validation view differs')
        for report in previous['comparison']:
            reports.append(report)
            shutil.copytree(args.baseline/report['label'], out/report['label'], dirs_exist_ok=True)

    def inspect(label, full_critic, checkpoint=None):
        if full_critic:
            values=evaluate_frames(model,rows,[0,0,-1,0,0,0])
        else:
            predicted=[]
            for start in range(0,len(rows),32):
                chunk=rows[start:start+32];n=len(chunk);chunk=chunk+[chunk[-1]]*(32-n)
                obs={key:np.stack([r['observations'][key] for r in chunk])
                     for key in ('state',*model.image_keys)}
                predicted.append(np.asarray(model.sample_actions(obs,argmax=True))[:n])
            actual=np.stack([r['actions'] for r in rows]);predicted=np.concatenate(predicted)
            values=dict(actor_actions=predicted,demo_actions=actual,actor_mse=((predicted-actual)**2).mean(-1))
        values.update(evaluate_likelihood(model,rows))
        report=save_framewise(out/label,rows,values,dict(policy='sac',
            checkpoint=str(checkpoint) if checkpoint else None,full_critic_available=full_critic,
            large_action=[0,0,-1,0,0,0],hardware_used=False,
            note='Live Actor is evaluated alone; older Q/target heads are not used for live Critic metrics.'))
        report.update(label=label,mean_abs_action=float(np.abs(values['actor_actions']).mean()),
            std_mean=float(values['actor_std'].mean()),saturation=float((np.abs(values['actor_actions'])>.95).mean()))
        reports.append(report);atomic_json(out/'comparison.json',reports)
        print(label,'mse',report['metrics']['actor_mse']['mean'],'nll',report['metrics']['actor_nll']['mean'],flush=True)

    for step in args.checkpoint_steps:
        cp=training/'checkpoints'/f'step_{step:08d}'
        state,_=restore_snapshot(cp,model.state);model=model.replace(state=state)
        inspect(f'learner-{step//2:04d}',True,cp)
    live=None
    if not args.skip_live:
        live=json.loads((out/'actor-metadata.json').read_text());raw=(out/'actor.msgpack').read_bytes()
        import hashlib
        if hashlib.sha256(raw).hexdigest()!=live['sha256']:raise ValueError('Actor hash mismatch')
        params=unfreeze(model.state.params)
        params['modules_actor']=serialization.from_bytes(model.state.params['modules_actor'],raw)
        params=freeze(params) if type(model.state.params).__name__=='FrozenDict' else params
        model=model.replace(state=model.state.replace(params=jax.device_put(params)))
        inspect(f'live-actor-{live["learner_step"]:04d}',False)
    atomic_json(out/'report.json',dict(status='completed',live_actor=live,frames=len(rows),
        validation_episode_ids=ids,comparison=reports,live_critic_available=False,hardware_used=False))
    render_comparison(out,reports)


if __name__=='__main__':main()
