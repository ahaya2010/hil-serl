#!/usr/bin/env python3
"""Summarize a completed shared-encoder joint SAC diagnostic, without rollout."""
import argparse
import csv
import html
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from usb_insertion.recording import atomic_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, required=True)
    args = parser.parse_args()
    root = args.experiment
    report = json.loads((root/'report.json').read_text())
    if report['status'] != 'completed':
        raise ValueError('Training is not complete')
    entries = report['evaluation']
    snapshots = []
    frame_orders = []
    for entry in (entries[0], entries[-1]):
        directory = root/'framewise'/f"step_{entry['total_critic_updates']:08d}"
        snapshots.append(dict(np.load(directory/'framewise.npz')))
        with (directory/'frames.csv').open() as stream:
            frame_orders.append([(r['episode'], r['step']) for r in csv.DictReader(stream)])
    if frame_orders[0] != frame_orders[1]:
        raise ValueError('Initial and final validation frames differ')
    first, last = snapshots
    np.testing.assert_array_equal(first['demo_actions'], last['demo_actions'])
    keys = ('online_gap', 'target_gap', 'actor_mse', 'actor_nll')
    titles = ('Online Q(demo) - Q(large)', 'Target-network Q(demo) - Q(large)',
              'Policy deterministic action MSE', 'Policy demonstration NLL')
    fig, axes = plt.subplots(2, 2, figsize=(16, 9), constrained_layout=True)
    for ax, key, title in zip(axes.flat, keys, titles):
        ax.plot(first[key], lw=.6, alpha=.65, label='Initial: pretrained critic20k + BC heads')
        ax.plot(last[key], lw=.6, alpha=.75, label='Final: joint SAC')
        if key.endswith('gap'):
            ax.axhline(0, color='gray', ls='--', lw=.7)
        if key == 'actor_nll':
            ax.set_yscale('symlog', linthresh=30)
        ax.set(title=title, xlabel='Identical held-out frame index', ylabel=key)
        ax.legend(fontsize=8); ax.grid(alpha=.2)
    fig.savefig(root/'comparison.png', dpi=150); plt.close(fig)
    steps = [e['learner_steps'] for e in entries]
    fig, axes = plt.subplots(2, 3, figsize=(16, 8), constrained_layout=True)
    for key in ('online_gap', 'target_gap'):
        axes[0, 0].plot(steps, [e['my_metrics'][key]['mean'] for e in entries], marker='o', label=key)
        axes[0, 1].plot(steps, [100*e['my_metrics'][key]['positive_fraction'] for e in entries], marker='o', label=key)
    axes[0, 0].axhline(0, color='gray', ls='--'); axes[0, 0].set_ylabel('Mean Q(demo)-Q(large)')
    axes[0, 1].set_ylabel('Frames ranked demo > large (%)')
    axes[0, 2].plot(steps, [e['my_metrics']['actor_mse']['mean'] for e in entries], marker='o', label='Action MSE')
    axes[0, 2].set_ylabel('Mean normalized action MSE')
    for name, label in (('actor_nll', 'Mean NLL'), ('actor_nll_median', 'Median NLL')):
        axes[1, 0].plot(steps, [e[name] for e in entries], marker='o', label=label)
    axes[1, 0].set_ylabel('NLL (negative log density)')
    axes[1, 1].plot(steps, [e['actor_std_mean'] for e in entries], marker='o', label='Pre-tanh std')
    axes[1, 1].plot(steps, [e['actor_mean_abs_action'] for e in entries], marker='o', label='Mean |mode action|')
    axes[1, 1].set_ylabel('Normalized action distribution')
    axes[1, 2].plot(steps, [e['alpha'] for e in entries], marker='o', label='Learned alpha')
    axes[1, 2].set_ylabel('Entropy temperature')
    for ax in axes.flat:
        ax.set_xlabel('Joint learner steps (2 critic updates each)'); ax.legend(fontsize=8); ax.grid(alpha=.2)
    fig.savefig(root/'training-trends.png', dpi=150); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4), constrained_layout=True)
    for group in entries[0]['terminal']:
        axes[0].plot(steps, [e['terminal'][group]['q_mean'] for e in entries], marker='o', label=group)
        axes[1].plot(steps, [e['terminal'][group]['mse'] for e in entries], marker='o', label=group)
    axes[0].axhline(0, color='gray', ls=':'); axes[0].axhline(1, color='gray', ls='--')
    axes[0].set(title='Recorded terminal actions: mean Q', ylabel='Success target 1; failure target 0')
    axes[1].set(title='Recorded terminal actions: calibration error', ylabel='Q MSE against true 0/1 target')
    for ax in axes:
        ax.set_xlabel('Joint learner steps'); ax.legend(fontsize=7); ax.grid(alpha=.2)
    fig.savefig(root/'terminal-calibration.png', dpi=150); plt.close(fig)
    series = []
    for entry in entries:
        series.append(dict(learner_steps=entry['learner_steps'], total_critic_updates=entry['total_critic_updates'],
            online_gap=entry['my_metrics']['online_gap']['mean'],
            online_positive_fraction=entry['my_metrics']['online_gap']['positive_fraction'],
            target_gap=entry['my_metrics']['target_gap']['mean'],
            target_positive_fraction=entry['my_metrics']['target_gap']['positive_fraction'],
            actor_mse=entry['my_metrics']['actor_mse']['mean'], actor_nll=entry['actor_nll'],
            actor_nll_median=entry['actor_nll_median'], actor_std=entry['actor_std_mean'],
            actor_mean_abs_action=entry['actor_mean_abs_action'], alpha=entry['alpha']))
    with (root/'metrics-summary.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(series[0]))
        writer.writeheader(); writer.writerows(series)
    summary = dict(initial=entries[0], final=entries[-1], frames=len(frame_orders[0]), series=series,
        frame_order_verified=True, sampling=report['sampling_counts'],
        per_frame_improvement={key:float((last[key] < first[key]).mean()) for key in ('actor_mse', 'actor_nll')},
        hardware_used=False, deployable=False,
        limitation='Single offline seed. Q preference is not measured task return; MSE/NLL are not task success rate.')
    policy_score_path = root/'policy-action-q.json'
    policy_score_html = ''
    if policy_score_path.exists():
        scores = json.loads(policy_score_path.read_text())
        summary['policy_action_q_audit'] = scores
        policy_score_html = (
            '<h2>最终策略动作的额外评分核验</h2><p>'
            f"相同{scores['frames']}个验证状态，在线双Q均值："
            f"策略动作 {scores['policy_q_mean']:.6f}，"
            f"记录的示教动作 {scores['recorded_q_mean']:.6f}；"
            f"策略评分更高的帧占 {100*scores['policy_ranked_above_recorded_fraction']:.2f}%。"
            '使用已保存的确定性策略动作，不重新随机采样。高评分不代表实机动作更好。'
            '<a href="policy-action-q.json">详细数值</a></p>')
    atomic_json(root/'comparison.json', summary)
    rows = ''.join('<tr>'+''.join('<td>'+html.escape(f'{v:.6g}' if isinstance(v, float) else str(v))+'</td>'
                                for v in row.values())+'</tr>' for row in series)
    headers = ''.join('<th>'+html.escape(key)+'</th>' for key in series[0])
    last_dir = f"framewise/step_{entries[-1]['total_critic_updates']:08d}/index.html"
    (root/'index.html').write_text('''<!doctype html><html lang="zh"><meta charset="utf-8">
<title>共享Critic20k转联合SAC</title><style>body{max-width:1350px;margin:30px auto;font:16px sans-serif;line-height:1.7}img{width:100%}table{border-collapse:collapse;font-size:12px}td,th{border:1px solid #ddd;padding:5px}.scroll{overflow:auto}</style>
<h1>共享Critic20k＋BC1000动作头：联合SAC</h1>
<p>固定67条成功示教＋100条失败数据，50:50均匀采样；batch256。保留三层512 Actor，其余按官方USB任务配置。每次learner更新Critic两次、Actor/温度各一次；共享编码器和Q/目标网络/优化器从Critic20k完整恢复。仅离线实验，未替换真机策略。</p>
<p>Q差为示教动作减纯Z负向大动作[0,0,-1,0,0,0]；目标网络Q不是TD目标。动作MSE衡量示教拟合，NLL衡量概率密度；两者都不是实机成功率。所有曲线横轴是联合learner步数，累计Critic次数另列。</p>
<img src="training-trends.png"><img src="terminal-calibration.png"><img src="comparison.png">'''+policy_score_html+'''<div class="scroll"><table><tr>'''+headers+'</tr>'+rows+'''</table></div><p>
<a href="'''+last_dir+'''">最终逐帧四图</a> · <a href="metrics-summary.csv">CSV</a> · <a href="comparison.json">统计</a> · <a href="report.json">完整记录</a> · <a href="http://127.0.0.1:39207/my-metrics">我的指标</a></p></html>''')
    print(root/'index.html')


if __name__ == '__main__':
    main()
