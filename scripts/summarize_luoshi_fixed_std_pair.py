#!/usr/bin/env python3
"""Compare completed, frozen-data fixed-sigma SAC controls."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    root = parser.parse_args().root
    summaries, metas = {}, {}
    fig, axes = plt.subplots(2, 2, figsize=(14, 8), constrained_layout=True)
    for name in ('no-bc', 'bc-mse10'):
        run = root/name
        training = run/'training'
        reports = json.loads((run/'evaluation/comparison.json').read_text())
        initial, final = reports
        metadata = json.loads((training/'checkpoints/step_00002000/metadata.json').read_text())
        metas[name] = metadata
        log = [json.loads(x) for x in (training/'metrics.jsonl').read_text().splitlines()]
        assert len(log) == 1000 and all(x['metrics']['temperature_updates'] == 0 for x in log)
        assert all(abs(x['metrics']['actor']['temperature']-.01) < 1e-8 for x in log)
        for label in ('learner-0000', 'learner-1000'):
            arr = np.load(run/'evaluation'/label/'framewise.npz')
            np.testing.assert_allclose(arr['actor_std'], .0001, rtol=1e-6)
        final_arrays = np.load(run/'evaluation/learner-1000/framewise.npz')
        summaries[name] = dict(initial=initial, final=final,
            terminal=metadata['validation']['terminal_diagnostic'],
            nll_median=float(np.median(final_arrays['actor_nll'])),
            sigma_min=float(final_arrays['actor_std'].min()), sigma_max=float(final_arrays['actor_std'].max()))
        points = [(0,initial['metrics'])]
        for checkpoint in sorted((training/'framewise').iterdir()):
            data = json.loads((checkpoint/'report.json').read_text())
            points.append((int(checkpoint.name.split('_')[1])//2, data['metrics']))
        x = [p[0] for p in points]
        axes[0,0].plot(x,[p[1]['actor_mse']['mean'] for p in points],'-o',label=name)
        axes[0,1].plot(x,[100*p[1]['online_gap']['positive_fraction'] for p in points],'-o',label=name)
        axes[1,0].plot(final_arrays['actor_mse'],linewidth=.6,label=name)
        axes[1,1].plot(final_arrays['online_gap'],linewidth=.6,label=name)
    a,b = metas.values()
    assert a['training_data'] == b['training_data'] and a['data_rng'] == b['data_rng']
    for field in ('sampling','partition_split','insertion_manifest_sha256'):
        assert a[field] == b[field]
    for name in ('no-bc','bc-mse10'):
        p=root/name/'training/checkpoints/step_00000000/metadata.json'
        if name=='no-bc':start=json.loads(p.read_text())['state_sha256']
        else:assert start==json.loads(p.read_text())['state_sha256']
    for ax,title,xlabel in zip(axes.flat,
            ('Validation action MSE','Online Q(demo) > Q(large): frames (%)',
             'Final deterministic action MSE per frame','Final Online Q(demo) - Q(large) per frame'),
            ('Learner steps','Learner steps','Frozen validation frame','Frozen validation frame')):
        ax.set(title=title,xlabel=xlabel);ax.grid(alpha=.25);ax.legend()
    axes[1,1].axhline(0,color='black',lw=.6)
    fig.savefig(root/'comparison.png',dpi=150);plt.close(fig)
    (root/'summary.json').write_text(json.dumps(summaries,indent=2))
    rows=''
    for name,s in summaries.items():
        f=s['final'];m=f['metrics']
        rows+=f'<tr><td>{name}</td><td>{m["actor_mse"]["mean"]:.6f}</td><td>{f["mean_abs_action"]:.6f}</td><td>{m["online_gap"]["mean"]:.6f}</td><td>{m["online_gap"]["positive_fraction"]:.2%}</td><td>{m["target_gap"]["positive_fraction"]:.2%}</td></tr>'
    (root/'index.html').write_text('<!doctype html><meta charset="utf-8"><style>body{font:17px sans-serif;margin:25px}td,th{padding:10px;border:1px solid #ddd}img{max-width:100%}</style><h1>固定σ=0.0001、α=0.01：BC-MSE对照</h1>'
        '<p>两组相同初始权重、冻结数据与采样种子，各1000 learner steps。A无BC，B仅在demo人工动作上加权重10的MSE。均未接入真机，未替换在线模型。</p>'
        '<table><tr><th>组</th><th>动作MSE</th><th>平均|动作|</th><th>Online Q差</th><th>Online正值比例</th><th>Target正值比例</th></tr>'+rows+'</table>'
        '<img src="comparison.png"><p>大动作固定为[0,0,-1,0,0,0]；Q差只是这一候选排序，不是真实回报。NLL受极小固定σ影响，不应与可学习σ实验直接按数值比较。</p>'
        '<p><a href="no-bc/evaluation/index.html">A组逐帧MSE/NLL/Online/Target图</a> · <a href="bc-mse10/evaluation/index.html">B组逐帧指标</a> · <a href="summary.json">完整数值</a> · <a href="commands.json">复现命令</a></p>')
    print(json.dumps({k:dict(mse=v['final']['metrics']['actor_mse']['mean'],
        qgap=v['final']['metrics']['online_gap'],abs_action=v['final']['mean_abs_action'],
        failure_q=v['terminal']['validation_failure']['q_mean']) for k,v in summaries.items()},indent=2))


if __name__ == '__main__':
    main()
