#!/usr/bin/env python3
"""Render replayed minibatch identities, images and policy samples for inspection."""
import argparse
from collections import Counter
import csv
import html
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--control', type=Path)
    args=parser.parse_args();out=args.output
    report=json.loads((out/'report.json').read_text())
    audit_config=json.loads((out/'config.json').read_text())
    original_config=json.loads((Path(audit_config['source'])/'config.json').read_text())
    split=json.loads((Path(original_config['source'])/'split.json').read_text())
    demo_ids=set(split['groups']['demo_train'])
    points=list(map(json.loads,(out/'trajectory.jsonl').read_text().splitlines()))
    batches=list(map(json.loads,(out/'batches.jsonl').read_text().splitlines()))
    complete=[p for p in points if p['stage'] in ('initial','joint')]
    baseline_mse=complete[0]['failure_mse']
    sustained=next((p['step'] for i,p in enumerate(complete[1:],1)
        if all(q['failure_mse']>baseline_mse for q in complete[i:])),None)
    first_substep=next(p for p in points[1:] if p['failure_mse']>baseline_mse)
    (out/'onset-definition.json').write_text(json.dumps(dict(
        first_substep_above_initial_mse=first_substep,
        first_completed_step_staying_above_initial_mse=sustained,
        assessed_through_step=complete[-1]['step'],
        exploratory_mean_q_threshold_step=report['onset']),indent=2))
    fig,axes=plt.subplots(2,3,figsize=(17,9),constrained_layout=True)
    for ax,key,title in zip(axes.flat[:3],('failure_q','failure_mse','demo_probe_mse'),
            ('Held-out failure terminals: mean Q (13 episodes)',
             'Held-out failure terminals: Q MSE against 0',
             'Fixed 64 demo frames: deterministic actor MSE')):
        ax.plot([p['step'] for p in complete],[p[key] for p in complete],label='After joint update')
        mid=[p for p in points if p['stage']=='critic_only']
        ax.plot([p['step'] for p in mid],[p[key] for p in mid],alpha=.55,label='After critic-only substep')
        ax.set_title(title);ax.legend(fontsize=8)
    ax=axes[1,0]
    for key,label in (('sample_abs','Actual stochastic action |a|'),('mean_train_abs','Training distribution mode |a|'),('std_train_mean','Pre-tanh std')):
        ax.plot([b['step'] for b in batches],[b[key] for b in batches],label=label)
    ax.set_title('Joint minibatch: policy outputs BEFORE update');ax.legend(fontsize=8)
    ax=axes[1,1]
    for key,label in (('recorded_q_mean','Q of recorded action'),('target_q_mean','Bellman TD target')):
        ax.plot([b['step'] for b in batches],[b[key] for b in batches],label=label)
    ax.set_title('Joint minibatch: critic regression values');ax.legend(fontsize=8)
    ax=axes[1,2];ax.bar([b['step'] for b in batches],[b['terminal_count'] for b in batches],width=1)
    ax.set_title('Terminal draws in both batches (512 samples)')
    for ax in axes.flat:
        ax.set_xlabel('Learner step (2 critic / 1 actor update)');ax.grid(alpha=.2)
        if sustained is not None:ax.axvline(sustained,color='red',linestyle='--',alpha=.5)
    fig.savefig(out/'onset-curves.png',dpi=140);plt.close(fig)
    control_html=''
    if args.control:
        control_points=list(map(json.loads,(args.control/'trajectory.jsonl').read_text().splitlines()))
        control_batches=list(map(json.loads,(args.control/'batches.jsonl').read_text().splitlines()))
        identical=len(batches)==len(control_batches) and all(
            a[k]==b[k] for a,b in zip(batches,control_batches) for k in ('critic_only','joint'))
        if not identical:raise ValueError('Control does not use identical sampled transitions')
        control_complete=[p for p in control_points if p['stage'] in ('initial','joint')]
        fig,axes=plt.subplots(1,3,figsize=(16,4),constrained_layout=True)
        for ax,key,title in zip(axes,('failure_q','failure_mse','demo_probe_mse'),
                ('Failure-terminal mean Q (target 0)','Failure-terminal Q MSE','Demo probe action MSE')):
            for series,label in ((complete,'Original joint updates'),(control_complete,'Actor update set to zero')):
                ax.plot([p['step'] for p in series],[p[key] for p in series],label=label)
            ax.set(title=title,xlabel='Learner steps');ax.grid(alpha=.2);ax.legend(fontsize=8)
        fig.savefig(out/'paired-control.png',dpi=150);plt.close(fig)
        (out/'paired-control.json').write_text(json.dumps(dict(identical_batches=True,
            sample_occurrences=len(batches)*512,normal=complete[-1],control=control_complete[-1],
            note='Same input batches/RNG; actor optimizer updates zero. Critic, shared encoder and temperature still update.'),indent=2))
        control_html='<h2>相同批次的20步对照</h2><p>仅将Actor优化器的更新置零，Critic、共享编码器和温度仍更新。已核验每次抽样的回合、步号、动作和标签一致。</p><img src="paired-control.png"><a href="paired-control.json">对照数值</a>'
    records=[]
    for folder in sorted(p for p in out.glob('batch-*') if p.is_dir()):
        b=json.loads((folder/'rows.json').read_text());step=b['step']
        draw=np.load(out/'draws'/f'{step:04d}.npz')
        compare=np.load(folder/'same-frame-before-after.npz')
        gains=draw['q_actor'].mean(0)-draw['q_recorded'].mean(0)
        # Representatives are explicit, not a claim they caused the update.
        indices=list(dict.fromkeys([int(np.argmax(gains)),int(np.argmax(abs(draw['sample']).max(1))),
            *np.linspace(0,255,6,dtype=int).tolist()]))[:8]
        fig,axs=plt.subplots(2,4,figsize=(18,10),constrained_layout=True)
        for ax,i in zip(axs.flat,indices):
            r=b['joint'][i];ax.imshow(Image.open(folder/f'joint-{i:03d}.png'));ax.set_xticks([]);ax.set_yticks([])
            fmt=lambda v:np.array2string(np.asarray(v),precision=3,suppress_small=True,max_line_width=100)
            ax.set_title(f'Batch index {i}; original step {r["step"]}\n{r["episode"]}',fontsize=8)
            ax.set_xlabel('recorded '+fmt(r['action'])+'\nmode '+fmt(draw['mean_train'][i])+
                '\nsampled '+fmt(draw['sample'][i])+f'\nQ(record)={draw["q_recorded"][:,i].mean():.4f}; Q(sample)={draw["q_actor"][:,i].mean():.4f}',fontsize=8)
        fig.suptitle(f'Learner step {step}: original current image + RNG-reconstructed training policy draw\n'
            'Six normalized action components; these sampled actions were NOT executed on the robot')
        fig.savefig(folder/'contact-sheet.png',dpi=140);plt.close(fig)
        summaries=[];cards=[]
        with (folder/'actions.csv').open('w') as f:
            writer=csv.writer(f);writer.writerow(['batch_index','episode','original_step','reward','terminal','recorded_action',
                'training_mode','reconstructed_training_sample','std','Q_recorded','Q_sample','TD_target',
                'eval_mode_before','eval_mode_after_critic','eval_mode_after_joint'])
            for i,r in enumerate(b['joint']):
                vals=dict(index=i,**r,mode=draw['mean_train'][i].tolist(),sample=draw['sample'][i].tolist(),
                    std=draw['std_train'][i].tolist(),q_recorded=float(draw['q_recorded'][:,i].mean()),
                    q_sample=float(draw['q_actor'][:,i].mean()),td_target=float(draw['td_target'][i]))
                writer.writerow([i,r['episode'],r['step'],r['reward'],r['terminal'],r['action'],vals['mode'],vals['sample'],vals['std'],
                    vals['q_recorded'],vals['q_sample'],vals['td_target'],compare['before_mean'][i].tolist(),
                    compare['after_critic_mean'][i].tolist(),compare['after_joint_mean'][i].tolist()])
                if i in indices:summaries.append(vals)
                cards.append(f'<article><h3>#{i} {html.escape(r["episode"])} / step {r["step"]}</h3>'
                    f'<img src="joint-{i:03d}.png"><img src="augmented-{i:03d}.png">'
                    '<p>左：存储的当前帧；右：本次训练增强后的输入。</p><pre>'+html.escape(json.dumps(vals,ensure_ascii=False,indent=2))+'</pre></article>')
        counts={stage:dict(samples=len(b[stage]),unique_episodes=len({r['episode'] for r in b[stage]}),
            success_demo_pool=sum(r['episode'] in demo_ids for r in b[stage]),
            failure_pool=sum(r['episode'] not in demo_ids for r in b[stage]),
            terminals=sum(r['terminal'] for r in b[stage]),rewards=Counter(r['reward'] for r in b[stage]))
            for stage in ('critic_only','joint')}
        row=dict(step=step,batches=counts,representatives=summaries)
        records.append(row)
        (folder/'index.html').write_text('<!doctype html><meta charset="utf-8"><style>body{font:15px sans-serif;margin:24px}article{display:inline-block;vertical-align:top;width:440px;border:1px solid #bbb;padding:12px;margin:5px}img{width:192px;image-rendering:auto}pre{white-space:pre-wrap;font-size:12px}</style>'
            f'<h1>第 {step} 个 learner step：第二批（联合更新）256 条逐帧详情</h1>'
            '<p>全部是离线计算动作，没有真机执行。模式值与随机采样动作分别列出；不能由高Q证明动作真的好。</p>'
            '<p><a href="actions.csv">全部动作 CSV</a> · <a href="rows.json">两批共512次抽样的回合/步号/标签清单</a> · <a href="critic-only.html">第一批：Critic-only 256帧</a></p>'+''.join(cards))
        (folder/'critic-only.html').write_text('<!doctype html><meta charset="utf-8"><style>article{display:inline-block;width:360px;vertical-align:top;margin:12px}img{width:192px}pre{white-space:pre-wrap}</style>'
            f'<h1>第{step}步第一批：仅更新Critic</h1><p>此子步Actor没有梯度更新；此页给出当前帧及实际记录动作。第二批的Actor采样见<a href="index.html">联合更新详情</a>。</p>'+
            ''.join(f'<article><h3>#{i} {html.escape(r["episode"])} / {r["step"]}</h3><img src="critic_only-{i:03d}.png"><pre>{html.escape(json.dumps(r,ensure_ascii=False,indent=2))}</pre></article>' for i,r in enumerate(b['critic_only'])))
    (out/'batch-summary.json').write_text(json.dumps(records,indent=2,ensure_ascii=False))
    (out/'index.html').write_text('<!doctype html><meta charset="utf-8"><style>body{font:17px sans-serif;max-width:1500px;margin:24px auto}img{max-width:100%}</style>'
        '<h1>10k联合训练：退化起点与原训练批次复现</h1>'
        f'<p>红线：第{sustained}步结束后的失败终局Q均方误差开始持续高于初始值（持续性仅指本次重放区间）。第2步第一次Critic更新已短暂上升，第二次又回落。不是坏数据因果判定。固定验证帧逐步测量，训练集未新增数据。</p>'
        '<p>原实验未逐帧保存训练动作。本页动作按保存的参数、采样器及随机数状态重建；浮点重算并非逐位一致，误差见复现报告。</p>'
        '<img src="onset-curves.png"><p><a href="report.json">复现验证结果</a> · <a href="trajectory.jsonl">逐子步验证指标</a> · <a href="batches.jsonl">全部抽样清单</a></p>'+control_html+
        ''.join(f'<h2>第 {r["step"]} 步</h2><a href="batch-{r["step"]:04d}/index.html">查看当前帧、重建的采样动作、前后策略输出、Q和TD目标</a><img src="batch-{r["step"]:04d}/contact-sheet.png">' for r in records))


if __name__=='__main__':main()
