#!/usr/bin/env python3
"""Summarize four matched offline SAC runs: sigma regime x mean BC loss."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


GROUPS = (
    ('A', 'learned-no-bc', 'Learned sigma, no BC', False, 0),
    ('B', 'learned-bc-mse10', 'Learned sigma, BC x10', False, 10),
    ('C', 'no-bc', 'Fixed sigma, no BC', True, 0),
    ('D', 'bc-mse10', 'Fixed sigma, BC x10', True, 10),
)


def read_json(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    root = parser.parse_args().root.resolve()
    summary, reference = {}, None
    curves, axes = plt.subplots(2, 3, figsize=(18, 9), constrained_layout=True)
    frames, frame_axes = plt.subplots(3, 1, figsize=(17, 12), constrained_layout=True)
    rows = ''
    for letter, name, title, fixed, weight in GROUPS:
        run = root/name
        training = run/'training'
        initial, final = read_json(run/'evaluation/comparison.json')
        start = read_json(training/'checkpoints/step_00000000/metadata.json')
        end = read_json(training/'checkpoints/step_00002000/metadata.json')
        log = [json.loads(line) for line in (training/'metrics.jsonl').read_text().splitlines()]
        assert len(log) == 1000 and end['learner_steps'] == 1000
        assert all(row['metrics']['temperature_updates'] == 0 for row in log)
        assert all(abs(row['metrics']['actor']['temperature']-.01) < 1e-8 for row in log)
        settings = end['model']['sac']
        assert settings['fixed_temperature'] == .01
        assert settings['bc_actor_weight'] == weight
        assert settings.get('fixed_std') == (.0001 if fixed else None)
        if reference is None:
            reference = (start, end, initial)
        else:
            assert settings.get('train_resnet', False) == reference[1]['model']['sac'].get('train_resnet', False)
            assert start['state_sha256'] == reference[0]['state_sha256']
            for key in ('training_data', 'partition_split', 'data_rng', 'sampling',
                        'insertion_manifest_sha256'):
                assert end[key] == reference[1][key], key
            assert initial['episode_boundaries'] == reference[2]['episode_boundaries']
            # Identical serialized parameters; different distribution configs
            # can cause small float32/XLA fusion differences in inference.
            np.testing.assert_allclose(initial['metrics']['actor_mse']['mean'],
                                       reference[2]['metrics']['actor_mse']['mean'], rtol=1e-5)
        values = np.load(run/'evaluation/learner-1000/framewise.npz')
        assert len(values['actor_mse']) == 3365
        if fixed:
            for stage in ('learner-0000', 'learner-1000'):
                np.testing.assert_allclose(np.load(run/'evaluation'/stage/'framewise.npz')['actor_std'],
                                           .0001, rtol=1e-6)
        terminal = end['validation']['terminal_diagnostic']['validation_failure']
        summary[letter] = dict(name=name, title=title, initial=initial, final=final,
                               failure_terminal=terminal, sigma_min=float(values['actor_std'].min()),
                               sigma_max=float(values['actor_std'].max()),
                               sigma_percentiles=dict(zip(('p50', 'p90', 'p95', 'p99'),
                                   np.percentile(values['actor_std'], [50, 90, 95, 99]).tolist())),
                               sigma_fraction_ge_01=float((values['actor_std'] >= .1).mean()))
        points = [(0, initial['metrics'])]
        terminal_points = [(0, start['validation']['terminal_diagnostic']['validation_failure'])]
        for checkpoint in sorted((training/'framewise').glob('step_*')):
            step = int(checkpoint.name.split('_')[1])
            if step == 0:
                continue
            points.append((step//2, read_json(checkpoint/'report.json')['metrics']))
            meta = read_json(training/'checkpoints'/checkpoint.name/'metadata.json')
            terminal_points.append((step//2, meta['validation']['terminal_diagnostic']['validation_failure']))
        label = f'{letter}: {title}'
        color = f'C{len(summary)-1}'
        for ax, metric, field, multiplier in (
                (axes[0, 0], 'actor_mse', 'mean', 1),
                (axes[0, 1], 'online_gap', 'positive_fraction', 100),
                (axes[0, 2], 'target_gap', 'positive_fraction', 100)):
            ax.plot([p[0] for p in points], [p[1][metric][field]*multiplier for p in points],
                    '-o', label=label, color=color)
        axes[1, 0].plot([p[0] for p in terminal_points], [p[1]['q_mean'] for p in terminal_points],
                        '-o', label=label, color=color)
        axes[1, 1].plot([0, 1000], [initial['mean_abs_action'], final['mean_abs_action']],
                        '-o', label=label, color=color)
        axes[1, 2].plot([0, 1000], [initial['std_mean'], final['std_mean']],
                        '-o', label=label, color=color)
        for ax, key in zip(frame_axes, ('online_gap', 'target_gap', 'actor_mse')):
            ax.plot(values[key], lw=.65, alpha=.8, label=label, color=color)
        m = final['metrics']
        rows += (f'<tr><td>{letter}</td><td>{"可学习" if not fixed else "固定0.0001"}</td>'
                 f'<td>{weight}</td><td>{m["actor_mse"]["mean"]:.6f}</td>'
                 f'<td>{final["mean_abs_action"]:.6f}</td><td>{final["std_mean"]:.6f}</td>'
                 f'<td>{m["online_gap"]["positive_fraction"]:.2%}</td>'
                 f'<td>{m["target_gap"]["positive_fraction"]:.2%}</td><td>{terminal["q_mean"]:.6f}</td></tr>')
    titles = ('Validation action MSE', 'Online Q(demo) > Q(large): frames (%)',
              'Target Q(demo) > Q(large): frames (%)', 'Zero-reward validation terminal Q (target 0)',
              'Mean absolute deterministic action (endpoints)', 'Pre-tanh sigma mean (endpoints)')
    for ax, title in zip(axes.flat, titles):
        ax.set(title=title, xlabel='Learner steps')
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    axes[1, 2].set_yscale('log')
    for ax, title in zip(frame_axes, ('Online Q(demo) - Q(large)',
                                    'Target Qbar(demo) - Qbar(large), not TD target',
                                    'Deterministic actor action MSE')):
        ax.set(title=title, xlabel='Frozen demonstration validation frame')
        ax.axhline(0, color='black', lw=.6)
        ax.grid(alpha=.2)
        ax.legend()
    curves.savefig(root/'four-way-curves.png', dpi=140)
    frames.savefig(root/'four-way-framewise.png', dpi=140)
    plt.close('all')
    (root/'four-way-summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    mse = {k: v['final']['metrics']['actor_mse']['mean'] for k, v in summary.items()}
    contrasts = {
        'BC_with_learned_sigma_B_vs_A_mse_reduction': 1-mse['B']/mse['A'],
        'BC_with_fixed_sigma_D_vs_C_mse_reduction': 1-mse['D']/mse['C'],
        'fixed_vs_learned_without_BC_C_over_A_mse_ratio': mse['C']/mse['A'],
        'fixed_vs_learned_with_BC_D_over_B_mse_ratio': mse['D']/mse['B'],
    }
    (root/'four-way-contrasts.json').write_text(json.dumps(contrasts, indent=2)+'\n')
    initial = summary['A']['initial']
    interpretation = (
        f'<p>共同初始动作MSE={initial["metrics"]["actor_mse"]["mean"]:.6f}，'
        f'Online正Q差比例={initial["metrics"]["online_gap"]["positive_fraction"]:.2%}，'
        f'平均|动作|={initial["mean_abs_action"]:.6f}。A/B初始平均σ={initial["std_mean"]:.6f}。</p>'
        '<h2>配对比较</h2><ul>'
        f'<li>可学习σ下加BC（B对A）：MSE降低{1-mse["B"]/mse["A"]:.2%}。</li>'
        f'<li>固定σ下加BC（D对C）：MSE降低{1-mse["D"]/mse["C"]:.2%}。</li>'
        f'<li>不加BC时，固定小σ（C）的MSE是可学习σ（A）的{mse["C"]/mse["A"]:.3f}倍。</li>'
        f'<li>加BC时，固定小σ（D）的MSE是可学习σ（B）的{mse["D"]/mse["B"]:.3f}倍。</li></ul>'
        '<p>以上是本次单种子、1000步、固定α的条件性结论，不能外推为所有SAC任务的规律。'
        '固定σ同时改变采样动作、TD备份及Actor梯度，不能仅凭四组末值确定每条作用路径。</p>'
        f'<p>B组平均σ增长到{summary["B"]["final"]["std_mean"]:.5f}，'
        f'中位数为{summary["B"]["sigma_percentiles"]["p50"]:.5f}，'
        f'有{summary["B"]["sigma_fraction_ge_01"]:.2%}的帧×动作分量σ≥0.1。'
        'BC约束均值有效，但不能据此认为随机采样动作也保持很小；D组则固定采样标准差。'
        '还需对照初始化的Critic候选排序与零奖励终局校准，不能只看MSE。</p>')
    links = ''.join(f'<li><a href="{name}/evaluation/index.html">{letter}：{title}逐帧详情</a></li>'
                    for letter, name, title, _, _ in GROUPS)
    train_resnet = reference[1]['model']['sac'].get('train_resnet', False)
    backbone_note = ('ResNet主干解冻，由Critic梯度更新；Actor使用共享特征。' if train_resnet
                     else 'ResNet主干冻结；共享编码器的池化与投影层仍可更新。')
    command_links = ('<a href="commands-ab.json">A/B命令</a> · <a href="commands.json">C/D命令</a>'
                     if (root/'commands-ab.json').exists() else '<a href="commands.json">四组命令</a>')
    (root/'four-way.html').write_text('<!doctype html><meta charset="utf-8"><style>body{font:17px sans-serif;margin:26px;line-height:1.6}td,th{padding:8px;border:1px solid #ddd}table{border-collapse:collapse}img{max-width:100%}</style>'
        '<h1>标准差方案 × BC-MSE：四组离线对照</h1>'
        f'<p><strong>{backbone_note}</strong></p>'
        '<p>相同初始参数、冻结训练数据、种子43、50:50采样；各1000 learner steps（Critic更新2000次），α恒0.01，Actor/Critic学习率均1e-6。BC仅监督训练demo人工动作。</p>'
        '<p>A/B保留原BC学出的标准差并继续学习；C/D从开始即固定σ=0.0001。它比较的是两种标准差方案，同时改变初值与可学习性，不能单独归因于“冻结”。旧两组页面的A/B现在统一称C/D。</p>'
        '<table><tr><th>组</th><th>σ</th><th>BC权重</th><th>动作MSE ↓</th><th>平均|动作|</th><th>平均σ</th><th>Online正Q差比例 ↑</th><th>Target正Q差比例 ↑</th><th>零奖励终局Q→0</th></tr>'+rows+'</table>'
        +interpretation+
        '<p>同一10条示教验证回合、3365帧；终局指标来自7条视觉奖励为0的验证回合，不等同于全部人工失败。目标网络图为同一帧候选动作的评分差，不是Bellman目标。大动作固定[0,0,-1,0,0,0]；排序好坏仅针对这一候选。</p>'
        '<img src="four-way-curves.png"><img src="four-way-framewise.png">'
        '<p>动作MSE反映贴近示教，不能证明真机成功率。不同方差的NLL尺度不可直接解释为动作误差大小。单种子实验；未接入真机，未替换在线模型。</p><ul>'+links+'</ul>'
        '<p><a href="four-way-summary.json">完整数值</a> · '+command_links+'</p>')
    print(json.dumps({k: dict(mse=v['final']['metrics']['actor_mse']['mean'],
                              std=v['final']['std_mean'],
                              q_positive=v['final']['metrics']['online_gap']['positive_fraction'],
                              failure_q=v['failure_terminal']['q_mean']) for k, v in summary.items()}, indent=2))


if __name__ == '__main__':
    main()
