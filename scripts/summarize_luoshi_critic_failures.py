#!/usr/bin/env python3
"""Summarize terminal calibration and fixed candidate scores, without hardware."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    root = args.run
    report = json.loads((root / 'report.json').read_text())
    if report['status'] != 'completed':
        raise ValueError('Training not completed')
    values = report['evaluation']
    if not all(v['actor_and_temperature_frozen'] for v in values):
        raise ValueError('Actor freeze check failed')
    steps = [v['step'] for v in values]
    table = []
    for v in values:
        row = dict(step=v['step'], alpha=v['alpha'])
        for group in ('demo_train_success', 'demo_validation_success',
                      'failure_train_failure', 'failure_validation_failure'):
            row[group+'_q'] = v['terminal'][group]['q_mean']
            row[group+'_mse'] = v['terminal'][group]['mse']
        row['heldout_bc_x4_above_bc'] = v['ranking']['failure_validation']['candidates']['bc_x4']['above_bc']
        table.append(row)
    summary = dict(status='completed', table=table, sampling_counts=report['sampling_counts'],
                   actor_frozen=True, hardware_used=False, deployable=False)
    (root / 'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    for group, label in [('demo_train_success', 'Demo train success'),
                         ('demo_validation_success', 'Demo held-out success'),
                         ('failure_train_failure', 'Failure train'),
                         ('failure_validation_failure', 'Failure held-out')]:
        axes[0, 0].plot(steps, [v['terminal'][group]['q_mean'] for v in values], 'o-', label=label)
        axes[0, 1].plot(steps, [v['terminal'][group]['mse'] for v in values], 'o-', label=label)
    axes[0, 0].axhline(0, color='gray', linestyle=':')
    axes[0, 0].axhline(1, color='gray', linestyle='--')
    axes[0, 0].set(title='Recorded terminal actions: Q calibration', ylabel='Mean Q')
    axes[0, 1].set(title='Recorded terminal actions: error vs true 0/1 target', ylabel='Q MSE')
    for name, label in [('bc_x4', 'BC x4'), ('axis0_+1_0.5', 'Component 0 = +0.5'),
                        ('axis2_-1_1.0', 'Component 2 = -1 (outside data range)'),
                        ('axis5_+1_0.5', 'Component 5 = +0.5 (outside data range)')]:
        axes[1, 0].plot(steps, [100*v['ranking']['failure_validation']['candidates'][name]['above_bc']
                               for v in values], 'o-', label=label)
        axes[1, 1].plot(steps, [v['ranking']['failure_validation']['candidates'][name]['gap_vs_bc']
                               for v in values], 'o-', label=label)
    axes[1, 0].set(title='Held-out failure states: candidate ranked above BC', ylabel='Observations (%)', ylim=(-3, 103))
    axes[1, 1].set(title='Held-out failure states: candidate Q minus BC Q', ylabel='Mean Q difference')
    for ax in axes.flat:
        ax.set_xlabel('Critic-only optimizer updates')
        ax.grid(alpha=.25)
        ax.legend(fontsize=8)
    fig.suptitle('Fixed BC5500; uniform 50% demo / 50% failure; project SAC defaults')
    fig.savefig(root / 'critic-failures.png', dpi=160)
    (root / 'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Critic diagnostic</title>'
        '<h1>示教＋失败数据：固定BC5500的Critic诊断</h1>'
        '<p>仅离线诊断；下图候选评分不等于候选动作的真实实机回报。Actor保持固定。</p>'
        '<img style="max-width:100%" src="critic-failures.png">'
        '<p><a href="summary.json">终局结果</a> · <a href="evaluation.json">所有候选评分</a>'
        ' · <a href="action-support.json">动作分布</a> · <a href="config.json">配置</a></p>')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
