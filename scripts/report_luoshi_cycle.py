#!/usr/bin/env python3
"""Summarize full USB cycles from committed data and held-out policy rollouts."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    read = lambda path: json.loads((root / path).read_text())
    dataset = read('dataset-final/manifest.json')
    stages = ['bc-initial', 'bc-corrected-1', 'bc-corrected-2', 'bc-goal', 'bc-precision']
    reports = [read(stage+'/report.json') for stage in stages]
    independent = read('final-selected-independent/report.json')
    challenge = read('final-selected-challenge/report.json')
    corrections = [read(f'corrections-{i}/report.json') for i in (1, 2, 3)]
    expected = dataset['identity']
    assert all(r['identity'] == expected for r in [*reports, independent, challenge])
    training_seeds = {e['summary']['seed'] for e in dataset['episodes'] if e['split'] == 'train'}
    for report in corrections:
        assert not report['human_participated']
        training_seeds.update(e['seed'] for e in report['episodes'])
    assert not training_seeds & set(independent['seeds']+challenge['seeds']+reports[0]['evaluation']['seeds'])
    for result in [independent, challenge, *[r['evaluation'] for r in reports]]:
        assert result['interventions'] is False
        for e in result['episodes']:
            assert e['source_counts']['scripted_expert'] == e['source_counts']['human'] == 0
            if e['success']:
                assert e['inserted'] and e['withdrawn'] and e['return_position_error_m'] < .003
                assert e['return_rotation_error_rad'] < .025
    fig, axes = plt.subplots(2, 2, figsize=(16, 10), layout='constrained')
    labels = ['Initial BC', 'Correction 1', 'Correction 2', '+ goal features', '+ precision replay / correction 3']
    for label, report in zip(labels, reports):
        axes[0, 0].semilogy([m['step'] for m in report['metrics']],
                            [m['normalized_action_mse'] for m in report['metrics']], label=label)
    axes[0, 0].set(title='Held-out demonstration action error', xlabel='Optimizer updates', ylabel='Action MSE')
    axes[0, 0].legend()
    evaluations = [r['evaluation'] for r in reports]+[independent, challenge]
    eval_labels = ['BC', 'Corr. 1', 'Corr. 2', 'Goal', 'Precision', 'Fresh 40', '1.25x']
    bars = axes[0, 1].bar(eval_labels, [r['success_rate'] for r in evaluations], color=['#718096', '#718096', '#718096', '#2495a8', '#13746e', '#13746e', '#d38b37'])
    for bar, result in zip(bars, evaluations):
        axes[0, 1].text(bar.get_x()+bar.get_width()/2, bar.get_height()+.02,
                        f"{result['successes']}/{result['count']}", ha='center')
    axes[0, 1].set(title='Complete cycle, policy only', ylabel='Success fraction', ylim=(0, 1.17))
    for i, report in enumerate(corrections):
        counts = {k: sum(e['source_counts'][k] for e in report['episodes']) for k in ('policy', 'scripted_expert')}
        axes[1, 0].bar(i, counts['policy'], color='#2495a8', label='Policy actions' if i == 0 else None)
        axes[1, 0].bar(i, counts['scripted_expert'], bottom=counts['policy'], color='#d38b37',
                       label='Scripted expert correction' if i == 0 else None)
    axes[1, 0].set(xticks=[0, 1, 2], xticklabels=['Round 1', 'Round 2', 'Round 3'], ylabel='Executed transitions',
                   title='Actual takeover data (human = 0)')
    axes[1, 0].legend()
    for label, result in zip(['Goal', 'Precision', 'Fresh'], [evaluations[3], evaluations[4], independent]):
        errors = [1000*e['return_position_error_m'] for e in result['episodes'] if e['success']]
        axes[1, 1].scatter([label]*len(errors), errors, alpha=.6)
    axes[1, 1].axhline(3, linestyle='--', color='#d38b37', label='3 mm criterion')
    axes[1, 1].set(title='Return error in successful full cycles', ylabel='Position error (mm)', ylim=(0, 3.5))
    axes[1, 1].legend()
    for ax in axes.flat:
        ax.grid(axis='y', alpha=.2)
    fig.suptitle('Left AR5 / AG95 family / D405 + ZED Mini / fixed desktop dock\n10 cm position ball, 0.15 rad rotation ball; simulated contact task', fontsize=13)
    fig.savefig(root/'training-results.png', dpi=160)
    plt.close(fig)
    inventory = dict(identity=expected, dataset_splits=dict(Counter(e['split'] for e in dataset['episodes'])),
        transitions=dataset['counts'], stages={}, corrections={}, independent=independent,
        challenge=challenge, training_method='BC with three rounds of successful expert correction aggregation; later goal-relative features and precision oversampling; no SAC claim',
        human_participated=False, selection=read('selection.json'), checkpoints=[])
    for stage, report in zip(stages, reports):
        inventory['stages'][stage] = dict(checkpoint=report['best_checkpoint'],
            validation_mse=min(m['normalized_action_mse'] for m in report['metrics']),
            updates=report['metrics'][-1]['step'], evaluation=report['evaluation'])
    for i, report in enumerate(corrections, 1):
        inventory['corrections'][str(i)] = dict(episodes=len(report['episodes']), successes=report['successes'],
            assisted=sum(e['correction_steps'] > 0 for e in report['episodes']),
            sources={k: sum(e['source_counts'][k] for e in report['episodes']) for k in ('policy', 'scripted_expert', 'human')},
            successful_correction_steps=sum(e['correction_steps'] for e in report['episodes'] if e['success']))
    for path in sorted(root.glob('bc-*/checkpoints/step_*/state.msgpack')):
        inventory['checkpoints'].append(dict(path=str(path.relative_to(root)), bytes=path.stat().st_size,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    (root/'artifact-index.json').write_text(json.dumps(inventory, indent=2)+'\n')
    print(json.dumps({k: inventory[k] for k in ('dataset_splits', 'transitions', 'corrections')}, indent=2))
    print('Autonomous cycles:', [(label, r['successes'], r['count']) for label, r in zip(eval_labels, evaluations)])


if __name__ == '__main__':
    main()
