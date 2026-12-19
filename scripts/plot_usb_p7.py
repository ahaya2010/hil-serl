#!/usr/bin/env python3
"""Plot the completed USB P7a success comparison with reset-sampling intervals."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    args = p.parse_args()
    report = json.loads((args.run_dir/'report.json').read_text())
    if report['status'] != 'completed':
        raise ValueError('Only plot a complete, valid evaluation')
    labels = {'random': 'Random', 'expert': 'Privileged geometric expert',
              'bc_shared': 'Shared BC (matched encoder)', 'sac_none': 'SAC + demo',
              'sac_scripted': 'SAC + scripted correction', 'sac_human': 'SAC after human correction*',
              'bc_dual_reference': 'Separate A/B BC reference*'}
    rows = [report['policies'][name]['overall'] for name in labels]
    if any(row['episodes'] != 100 for row in rows):
        raise ValueError('Incomplete test set')
    rates = np.array([r['success_rate'] for r in rows])*100
    intervals = np.array([r['success_wilson95'] for r in rows])*100
    positions = np.arange(len(rows))
    fig, axis = plt.subplots(figsize=(10, 5.3), layout='constrained')
    axis.barh(positions, rates, height=.6, color=['#9ba6b2', '#9ba6b2', '#218c91',
              '#527bb7', '#527bb7', '#9ba6b2', '#9ba6b2'])
    # Roundoff at the exact 0/100% boundaries must not create negative widths.
    widths = np.maximum(0., np.stack([rates-intervals[:, 0], intervals[:, 1]-rates]))
    axis.errorbar(rates, positions, xerr=widths,
                  fmt='none', color='#203047', capsize=4, linewidth=1.3)
    axis.set_yticks(positions, list(labels.values()))
    axis.invert_yaxis()
    axis.set_xlim(-1, 113)
    axis.set_xticks([0, 20, 40, 60, 80, 100], ['0%', '20%', '40%', '60%', '80%', '100%'])
    axis.axvline(80, color='#c45b45', linestyle='--', linewidth=1, label='80% engineering target')
    for position, row, interval in zip(positions, rows, intervals):
        axis.text(interval[1]+1.7, position, f"{row['successes']}/100", va='center', fontsize=10)
    axis.set_title('USB A/B autonomous local insertion — P7a', loc='left', fontweight='bold', pad=16)
    axis.set_xlabel('100 unseen resets per policy: 50 A + 50 B. Whiskers: 95% Wilson intervals.')
    axis.legend(loc='lower right', frameon=False, fontsize=9)
    axis.grid(axis='x', alpha=.15)
    axis.set_axisbelow(True)
    for side in ('top', 'right', 'left'):
        axis.spines[side].set_visible(False)
    fig.suptitle('Single training seed; all evaluation interventions disabled.\n'
                 '* Descriptive references with different architecture or additional training.',
                 fontsize=9, color='#526171', y=-.015)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for extension in ('png', 'svg'):
        fig.savefig(args.output_dir/f'success-rates.{extension}', dpi=180, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    main()
