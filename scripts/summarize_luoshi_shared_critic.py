#!/usr/bin/env python3
"""Compare fixed-frame critic ordering and policy NLL without task-success claims."""
import argparse
import csv
import html
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from usb_insertion.recording import atomic_json


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--experiment',type=Path,required=True);args=p.parse_args()
    root=args.experiment;report=json.loads((root/'report.json').read_text())
    if report['status']!='completed':raise ValueError('Experiment not finished')
    entries=report['evaluation'];last=entries[-1]['step']
    baseline=np.load(root/'baseline/framewise.npz')
    initial=np.load(root/'framewise/step_00000000/framewise.npz')
    final=np.load(root/f'framewise/step_{last:08d}/framewise.npz')
    for candidate in (initial,final):
        np.testing.assert_array_equal(candidate['demo_actions'],baseline['demo_actions'])
    with (root/'baseline/frames.csv').open() as f:old_frames=list(csv.DictReader(f))
    with (root/f'framewise/step_{last:08d}/frames.csv').open() as f:new_frames=list(csv.DictReader(f))
    assert [(r['episode'],r['step']) for r in old_frames]==[(r['episode'],r['step']) for r in new_frames]
    keys=['online_gap','target_gap','actor_mse','actor_nll']
    fig,axes=plt.subplots(2,2,figsize=(17,9),constrained_layout=True)
    titles=['Online critic: Q(demo) - Q(pure -Z)','Target network: Qbar(demo) - Qbar(pure -Z)',
            'Policy deterministic action MSE','Policy demonstration NLL (sum over 6 axes)']
    for ax,key,title in zip(axes.flat,keys,titles):
        if key in baseline:ax.plot(baseline[key],lw=.65,alpha=.5,color='gray',label='Old critic20k / BC5500')
        ax.plot(initial[key],lw=.65,alpha=.65,label='New initial / NLL BC1000')
        ax.plot(final[key],lw=.65,alpha=.8,label=f'New critic {last} updates')
        if key.endswith('gap'):ax.axhline(0,c='black',lw=.6)
        if key=='actor_nll':
            ax.set_yscale('symlog',linthresh=30);ax.set_ylabel('NLL (symlog; negative values valid)')
        elif key=='actor_mse':ax.set_ylabel('Mean squared normalized action error')
        else:ax.set_ylabel('Mean of Q1/Q2 difference')
        ax.set_title(title);ax.set_xlabel('Same 3,365 validation frames, concatenated by episode')
        ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.savefig(root/'comparison.png',dpi=150);plt.close(fig)
    steps=[r['step'] for r in entries]
    fig,axes=plt.subplots(2,2,figsize=(13,8),constrained_layout=True)
    for key in ['online_gap','target_gap']:
        axes[0,0].plot(steps,[r['my_metrics'][key]['mean'] for r in entries],marker='o',label=key)
        axes[0,1].plot(steps,[100*r['my_metrics'][key]['positive_fraction'] for r in entries],marker='o',label=key)
    axes[0,0].axhline(0,color='gray',ls='--');axes[0,0].set_ylabel('Mean Q(demo)-Q(large)')
    axes[0,1].set_ylabel('Frames where demo Q > large Q (%)')
    axes[1,0].plot(steps,[r['actor_nll'] for r in entries],marker='o',label='Mean NLL')
    axes[1,0].plot(steps,[r['actor_nll_median'] for r in entries],marker='o',label='Median NLL')
    axes[1,0].set_yscale('symlog',linthresh=30);axes[1,0].set_ylabel('NLL (symlog)')
    axes[1,1].plot(steps,[r['my_metrics']['actor_mse']['mean'] for r in entries],marker='o',label='Action MSE')
    axes[1,1].set_ylabel('Mean action MSE')
    for ax in axes.flat:ax.set_xlabel('Critic optimizer updates');ax.legend();ax.grid(alpha=.2)
    fig.savefig(root/'metric-trends.png',dpi=150);plt.close(fig)
    summary=dict(frames=len(new_frames),baseline=report['baseline'],initial=entries[0],final=entries[-1],
        equal_sample_budget=next((r for r in entries if r['step']==1250),None),
        nll_statistics={name:dict(mean=float(data['actor_nll'].mean()),median=float(np.median(data['actor_nll'])),
            p95=float(np.quantile(data['actor_nll'],.95)),p99=float(np.quantile(data['actor_nll'],.99)),
            max=float(data['actor_nll'].max())) for name,data in [('initial',initial),('final',final)]},
        sample_budget=dict(old_batch=16,new_batch=256,old20k=320000,new20k=5120000,new1250=320000),
        input_order_exactly_verified=True,hardware_used=False,deployable=False,
        framewise_improvement_fraction=dict(nll=float((final['actor_nll']<initial['actor_nll']).mean()),
                                           mse=float((final['actor_mse']<initial['actor_mse']).mean())))
    # Reconstruct the diagonal tanh-Gaussian from saved mode/std, then swap
    # location and scale independently. This is offline evaluation, not training.
    def swapped_nll(mode, scale):
        action=np.clip(final['demo_actions'].astype(np.float32),-1+1e-6,1-1e-6).astype(np.float64)
        latent=np.arctanh(action)
        location=np.arctanh(np.clip(mode.astype(np.float64),-1+1e-7,1-1e-7))
        scale=scale.astype(np.float64)
        return (.5*(((latent-location)/scale)**2+2*np.log(scale)+np.log(2*np.pi))).sum(-1)+np.log1p(-action**2).sum(-1)
    own0=swapped_nll(initial['actor_actions'],initial['actor_std'])
    own1=swapped_nll(final['actor_actions'],final['actor_std'])
    # Record numerical reconstruction error; inverse mode and Gaussian algebra
    # need not be bitwise identical to the model's float32 distribution.
    summary['nll_swap_diagnostic']=dict(
        initial_reconstructed_mean=float(own0.mean()),final_reconstructed_mean=float(own1.mean()),
        final_mean_initial_std=float(swapped_nll(final['actor_actions'],initial['actor_std']).mean()),
        initial_mean_final_std=float(swapped_nll(initial['actor_actions'],final['actor_std']).mean()),
        initial_std_mean=float(initial['actor_std'].mean()),final_std_mean=float(final['actor_std'].mean()),
        initial_reconstruction_mean_abs_error=float(abs(own0-initial['actor_nll']).mean()),
        final_reconstruction_mean_abs_error=float(abs(own1-final['actor_nll']).mean()),
        note='Approximate tanh-Gaussian reconstruction from saved mode/std; separate mu/sigma counterfactuals, not extra training')
    atomic_json(root/'comparison.json',summary)
    with (root/'metrics-summary.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['critic_updates','online_gap_mean','online_positive_fraction','target_gap_mean','target_positive_fraction','actor_mse','actor_nll','nll_median','pre_tanh_std_mean'])
        for r in entries:w.writerow([r['step'],r['my_metrics']['online_gap']['mean'],r['my_metrics']['online_gap']['positive_fraction'],r['my_metrics']['target_gap']['mean'],r['my_metrics']['target_gap']['positive_fraction'],r['my_metrics']['actor_mse']['mean'],r['actor_nll'],r['actor_nll_median'],r['actor_std_mean']])
    worst=np.argsort(final['actor_nll'])[-20:][::-1]
    atomic_json(root/'nll-outliers.json',[dict(new_frames[i],initial_nll=float(initial['actor_nll'][i]),final_nll=float(final['actor_nll'][i]),
        action=final['demo_actions'][i].tolist(),predicted=final['actor_actions'][i].tolist(),std=final['actor_std'][i].tolist()) for i in worst])
    table=''.join('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in [r['step'],round(r['my_metrics']['online_gap']['mean'],6),round(100*r['my_metrics']['online_gap']['positive_fraction'],2),round(r['my_metrics']['target_gap']['mean'],6),round(100*r['my_metrics']['target_gap']['positive_fraction'],2),round(r['my_metrics']['actor_mse']['mean'],6),round(r['actor_nll'],3)])+'</tr>' for r in entries)
    (root/'index.html').write_text('''<!doctype html><html lang="zh"><meta charset="utf-8"><title>共享编码器Critic诊断</title><style>body{max-width:1300px;margin:30px auto;font:16px sans-serif;line-height:1.65}img{width:100%}td,th{border:1px solid #ddd;padding:8px}table{border-collapse:collapse}</style><h1>共享编码器 Critic：成功＋失败数据</h1><p>固定与旧实验相同的训练/验证回合。Actor动作头和温度优化器未更新，共享编码器由Critic更新，因此策略会变化。仅离线诊断，未替换部署模型。</p><p>Q差为示教减纯Z负向大动作，正值代表这一对动作排序；目标网络Q不是TD训练目标。NLL越低，给示教动作的概率密度越高，可以为负；图中使用对称对数纵轴展示离群值。</p><img src="comparison.png"><img src="metric-trends.png"><table><tr><th>更新</th><th>在线Q差</th><th>在线正值%</th><th>目标Q差</th><th>目标正值%</th><th>动作MSE</th><th>NLL均值</th></tr>'''+table+'''</table><p>同为20k次更新，新batch256比旧batch16抽样多16倍；1250次的新实验与旧20k抽样量相同。架构、BC目标、折扣和batch同时改变，不能把变化单独归因于共享编码器。</p><p><a href="metrics-summary.csv">数值CSV</a> · <a href="comparison.json">完整对照</a> · <a href="nll-outliers.json">NLL离群帧</a> · <a href="http://127.0.0.1:39207/my-metrics">我的指标页面</a></p></html>''')
    print(root/'index.html')


if __name__=='__main__':main()
