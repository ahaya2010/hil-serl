#!/usr/bin/env python3
"""Compare frozen-data stochastic SAC runs with and without actor BC."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    reports = [json.loads((p/'report.json').read_text()) for p in (args.baseline, args.run)]
    if any(r['status'] != 'completed' for r in reports):
        raise ValueError('Both runs must be complete')
    for key in ('parent_sha256', 'source_hashes', 'batch_size', 'terminal_fraction', 'dataset_counts'):
        if reports[0]['config'][key] != reports[1]['config'][key]:
            raise ValueError('Not a matched comparison: '+key)
    if reports[0]['sampling_counts'] != reports[1]['sampling_counts']:
        raise ValueError('RL sampling counts changed')
    checkpoint_rngs = []
    for path, report in zip((args.baseline, args.run), reports):
        last_step = report['evaluation'][-1]['cumulative_updates']
        metadata = json.loads((path/'checkpoints'/f'step_{last_step:08d}'/'metadata.json').read_text())
        checkpoint_rngs.append(metadata['data_rng'])
    if checkpoint_rngs[0] != checkpoint_rngs[1]:
        raise ValueError('Final RL sampling RNG states differ')
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), constrained_layout=True)
    summary = []
    for path, report, label in zip((args.baseline, args.run), reports, ('SAC without BC', 'SAC + mean BC (10)')):
        values = report['evaluation']; x = [v['step'] for v in values]
        axes[0, 0].plot(x, [v['validation']['normalized_action_mse'] for v in values], '.-', label=label)
        axes[0, 1].plot(x, [v['validation']['active_axis_sign_error']*100 for v in values], '.-', label=label)
        axes[0, 2].plot(x, [v['action_dynamics']['demo_validation']['mean_abs_action'] for v in values], '.-', label=label)
        axes[1, 0].plot(x, [v['action_dynamics']['demo_validation']['gaussian_std_mean'] for v in values], '.-', label=label)
        axes[1, 1].plot(x, [v['terminal']['failure_train_failure']['q_mean'] for v in values], '.-', label=label+' train')
        axes[1, 1].plot(x, [v['terminal']['failure_validation_failure']['q_mean'] for v in values], '--', label=label+' held-out')
        axes[1, 2].plot(x, [v['ranking']['failure_validation']['candidates']['current_actor']['gap_vs_bc'] for v in values], '.-', label=label)
        last = values[-1]
        scores = np.load(path / f"scores-{last['step']}.npz")
        mean, std = scores['current_actions'], scores['gaussian_stds']
        samples = np.tanh(np.arctanh(np.clip(mean, -.999999, .999999))[None] +
                          std[None]*np.random.default_rng(43).normal(size=(32, *mean.shape)))
        summary.append(dict(run=str(path.resolve()), label=label, final=last,
            stochastic_probe=dict(method='32 fresh Gaussian draws per fixed observation; tanh(loc+std*epsilon)',
                mean_abs_action=float(abs(samples).mean()), saturation_fraction=float((abs(samples)>.95).mean()))))
    titles = [('Held-out expert action MSE', 'MSE'), ('Held-out active-axis wrong sign', '%'),
              ('Held-out expert: deterministic action size', 'Mean |action component|'),
              ('Learned exploration standard deviation', 'Pre-tanh Gaussian std'),
              ('Failure terminal Q (true target = 0)', 'Mean Q'),
              ('91 held-out failure states: actor preference', 'Q(current actor) - Q(BC5500)')]
    for ax, (title, ylabel) in zip(axes.flat, titles):
        ax.set(title=title, ylabel=ylabel, xlabel='Additional joint SAC updates')
        ax.grid(alpha=.25); ax.legend(fontsize=8)
    axes[0, 0].set_yscale('log'); axes[1, 0].set_yscale('log')
    axes[1, 1].axhline(0, color='gray', linestyle=':')
    fig.suptitle('Same critic20k + BC5500 initialization and RL samples; added BC supervision only')
    fig.savefig(args.run/'bc-comparison.png', dpi=150); plt.close(fig)
    (args.run/'bc-comparison.json').write_text(json.dumps(summary, indent=2)+'\n')
    page = args.run/'index.html'
    if page.exists():
        page.write_text(page.read_text()+'<h2>与无 BC 正则组对照</h2><img style="max-width:100%" src="bc-comparison.png">'
            '<p>动作 MSE 和标准差纵轴为对数刻度；这些离线指标不等同实机成功率。</p>'
            '<p><a href="bc-comparison.json">完整对照数值</a></p>')
    print(args.run/'bc-comparison.png')


if __name__ == '__main__':
    main()
