#!/usr/bin/env python3
"""Plot fixed-action rankings and actor drift after critic pretraining."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    root = args.run.resolve()
    report = json.loads((root / 'report.json').read_text())
    if report['status'] != 'completed':
        raise ValueError('Experiment has not completed')
    values = report['evaluation']
    ratio = report['config'].get('cta_ratio', 1)
    budget = report['config']['joint_updates']
    x = [v['step'] for v in values]
    curves = [('bc5500', 'Fixed BC5500'), ('bc_x4', 'Fixed BC x4'),
              ('axis2_-1_1.0', 'BC with Z = -1'),
              ('axis5_+1_0.5', 'BC with Rz = +0.5'), ('current_actor', 'Current actor')]
    fig, axes = plt.subplots(2, 3, figsize=(17, 9), constrained_layout=True)
    for color_index, (name, label) in enumerate(curves):
        color = f'C{color_index}'
        metrics = [v['ranking']['failure_validation']['candidates'][name] for v in values]
        axes[0, 0].plot(x, [v['q_mean'] for v in metrics], '.-', label=label, color=color)
        axes[0, 1].plot(x, [v['gap_vs_bc'] for v in metrics], '.-', label=label, color=color)
        if name != 'bc5500':
            axes[0, 2].plot(x, [100*v['above_bc'] for v in metrics], '.-', label=label, color=color)
    axes[0, 0].set(title='91 held-out failure states: predicted Q', ylabel='Mean of Q1 and Q2')
    axes[0, 1].set(title='Candidate Q minus fixed BC5500 Q', ylabel='Mean Q difference')
    axes[0, 1].axhline(0, color='gray', linestyle=':')
    axes[0, 2].set(title='Candidate ranked above fixed BC5500', ylabel='Observations (%)', ylim=(-3, 103))
    for group, label in [('demo_validation', 'Held-out demo'), ('failure_validation', 'Held-out failure')]:
        axes[1, 0].plot(x, [v['action_dynamics'][group]['mean_abs_action'] for v in values], '.-', label=label)
        axes[1, 1].plot(x, [v['action_dynamics'][group]['gaussian_std_mean'] for v in values], '.-', label=label+' std')
    axes[1, 0].set(title='Deterministic actor action magnitude', ylabel='Mean absolute normalized component')
    axes[1, 1].set(title='Gaussian std and entropy temperature', ylabel='Mean pre-tanh Gaussian std')
    alpha_ax = axes[1, 1].twinx()
    alpha_ax.plot(x, [v['alpha'] for v in values], 'k--', label='Alpha')
    alpha_ax.set_ylabel('Alpha')
    axes[1, 2].plot(x, [v['validation']['normalized_action_mse'] for v in values], '.-', label='Action MSE')
    axes[1, 2].set(title='Same 320 expert-validation observations', ylabel='Action MSE')
    sign_ax = axes[1, 2].twinx()
    sign_ax.plot(x, [100*v['validation']['active_axis_sign_error'] for v in values], '.--', color='tab:red', label='Wrong sign')
    sign_ax.set_ylabel('Active-axis wrong sign (%)'); sign_ax.legend(loc='lower right', fontsize=8)
    for ax in axes.flat:
        ax.set_xlabel(f'Additional learner steps ({ratio} critic updates per step)')
        ax.grid(alpha=.25); ax.legend(fontsize=8)
    handles, labels = axes[1, 1].get_legend_handles_labels()
    extra_handles, extra_labels = alpha_ax.get_legend_handles_labels()
    axes[1, 1].legend(handles+extra_handles, labels+extra_labels, loc='lower right', fontsize=8)
    pool_label = 'demo/online (success + failure)' if report['config'].get('additional_data') else 'demo/failure'
    fig.suptitle(f'Pretrained critic20k + BC5500: offline SAC; 50/50 {pool_label}; uniform sampling')
    fig.savefig(root / 'sac-candidate-and-policy.png', dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    for group, label in [('demo_train_success', 'Demo train success'),
                         ('demo_validation_success', 'Demo held-out success'),
                         ('failure_train_failure', 'Failure train'),
                         ('failure_validation_failure', 'Failure held-out')]:
        axes[0, 0].plot(x, [v['terminal'][group]['q_mean'] for v in values], '.-', label=label)
        axes[0, 1].plot(x, [v['terminal'][group]['mse'] for v in values], '.-', label=label)
    axes[0, 0].axhline(1, color='gray', linestyle='--'); axes[0, 0].axhline(0, color='gray', linestyle=':')
    axes[0, 0].set(title='Recorded terminal Q: success target 1, failure target 0', ylabel='Mean Q')
    axes[0, 1].set(title='Terminal error against true 0/1 target', ylabel='Q MSE')
    for name, label in [('bc5500', 'Fixed BC5500'), ('pure_z_minus_one', 'Pure [0,0,-1,0,0,0]'),
                        ('axis2_-1_1.0', 'BC with Z=-1'), ('current_actor', 'Current actor')]:
        axes[1, 0].plot(x, [v['single_observation'][name]['q_mean'] for v in values], '.-', label=label)
    axes[1, 0].set(title='Same single image/state: online-113605, step 42', ylabel='Mean of Q1 and Q2')
    lines = [json.loads(s) for s in (root / 'metrics.jsonl').read_text().splitlines()]
    # Smooth logged minibatch metrics only for readability, retaining raw JSONL.
    for key, color in [('critic', 'tab:blue'), ('actor', 'tab:orange')]:
        field = key+'_loss'
        ys = np.array([v['metrics'][key][field] for v in lines])
        win = min(20, len(ys))
        smooth = np.convolve(ys, np.ones(win)/win, mode='valid')
        axes[1, 1].plot([v['step'] for v in lines][win-1:], smooth, label=field+' (20-log mean)', color=color)
    axes[1, 1].set(title='Minibatch losses (not task success rate)', ylabel='Loss')
    for ax in axes.flat:
        ax.set_xlabel(f'Additional learner steps ({ratio} critic updates per step)')
        ax.grid(alpha=.25); ax.legend(fontsize=8)
    fig.savefig(root / 'sac-calibration-single-image.png', dpi=150)
    plt.close(fig)
    table = [{key: v[key] for key in ('step', 'cumulative_updates', 'alpha', 'validation',
                                     'action_dynamics', 'single_observation', 'terminal')}
             for v in values]
    (root / 'summary.json').write_text(json.dumps(table, indent=2)+'\n')
    (root / 'index.html').write_text('<!doctype html><meta charset="utf-8"><title>SAC after critic20k</title>'
        f'<h1>Critic预训练20k后：BC5500继续SAC {budget:,} learner steps</h1>'
        f'<p>横轴为新增learner steps；累计critic更新数＝20,000＋横轴×{ratio}。固定验证候选沿用上一轮；训练池：{pool_label}。'
        '仅离线实验，Q预测不是实机成功率，未改部署。</p>'
        '<img style="max-width:100%" src="sac-candidate-and-policy.png">'
        '<img style="max-width:100%" src="sac-calibration-single-image.png">'
        '<p>单帧对照使用的真实输入：</p><img src="single-input.png">'
        '<p><a href="config.json">配置</a> · <a href="summary.json">数值</a> · '
        '<a href="evaluation.json">全部候选评分</a> · <a href="report.json">完整报告</a></p>')
    print(root / 'index.html')


if __name__ == '__main__':
    main()
