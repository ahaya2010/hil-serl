#!/usr/bin/env python3
"""Summarize the CAD/camera experiment from saved reports, without rerunning training."""

import argparse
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

    def read(name):
        return json.loads((root / name).read_text())

    names = ('bc', 'hil-round1', 'hil-round2')
    reports = [read(name + '/report.json') for name in names]
    dataset = read('dataset/manifest.json')
    challenge = read('bc-challenged/report.json')
    restored = read('final-restored/report.json')
    staged = read('staged-sac/report.json')
    expected = dataset['identity']
    for report in [*reports, challenge, restored, staged, read('physics.json')]:
        assert report['identity'] == expected
    assert all(report['status'] == 'passed' for report in reports)
    assert staged['status'] == 'passed'

    def update_range(report):
        final = int(Path(report['checkpoint']).name.removeprefix('step_'))
        parent = report['config'].get('online_parent')
        start = int(Path(parent['checkpoint']).name.removeprefix('step_')) if parent else 0
        if 'start_update' in report:
            assert start == report['start_update']
            assert final - start == report['updates_this_run']
        return start, final

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), layout='constrained')
    metrics = reports[0]['metrics']
    axes[0, 0].semilogy([m['step'] for m in metrics],
                        [m['normalized_action_mse'] for m in metrics], color='#227d96')
    axes[0, 0].set(xlabel='BC optimizer updates', ylabel='Validation action MSE',
                   title='Held-out action prediction (40 episodes)')
    for name, report in zip(names[1:], reports[1:]):
        metrics = report['metrics']
        axes[1, 0].plot([m['step'] for m in metrics],
                        [m['critic/critic_loss'] for m in metrics], label=name)
    axes[1, 0].set(xlabel='Cumulative SAC optimizer updates', ylabel='Critic loss',
                   title='Actual learner updates; BC anchor weight = 100')
    axes[1, 0].legend()
    for offset, evaluations, label, color in (
        (-.18, [r['evaluation'] for r in reports], 'Standard reset', '#227d96'),
        (.18, [challenge, *[r['challenged'] for r in reports[1:]]], '2x reset', '#d9822b'),
    ):
        bars = axes[0, 1].bar(np.arange(3) + offset,
                              [r['success_rate'] for r in evaluations], width=.34,
                              label=label, color=color)
        for bar, result in zip(bars, evaluations):
            axes[0, 1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + .02,
                            f"{result['successes']}/{result['count']}", ha='center')
    labels = [Path(reports[0]['best_checkpoint']).name.replace('step_', 'BC ')]
    labels += [f'SAC {update_range(r)[1]}' for r in reports[1:]]
    axes[0, 1].set(xticks=np.arange(3), xticklabels=labels, ylim=(0, 1.3),
                   ylabel='Autonomous success rate', title='No corrections during evaluation')
    axes[0, 1].legend(loc='upper center')
    records = staged['records']
    times = np.arange(len(records)) / 20
    axes[1, 1].plot(times, [-r['geometry']['depth_m'] * 1000 for r in records],
                    label='Tip gap to socket')
    axes[1, 1].axvline(staged['policy_switch_step'] / 20, color='#d9822b',
                       linestyle='--', label='Switch to SAC')
    axes[1, 1].axhline(0, color='gray', linestyle=':')
    axes[1, 1].set(xlabel='Simulation time (s)', ylabel='Axial gap (mm)',
                   title='Continuous known-fixture approach -> SAC')
    axes[1, 1].legend()
    for ax in axes.flat:
        ax.grid(alpha=.2)
    fig.suptitle('AR5 / official AG95 CAD / D405 + ZED Mini candidates / 72 cm table')
    fig.savefig(root / 'training-results.png', dpi=160)
    plt.close(fig)

    inventory = dict(identity=expected, demonstration_episodes={},
                     demonstration_transitions=dataset['counts'], rounds={},
                     bc_best=reports[0]['best_checkpoint'], sac_final=reports[-1]['checkpoint'],
                     final_restored={key: restored[key] for key in ('count', 'successes', 'success_rate')},
                     staged=dict(success=staged['success'], steps=staged['total_steps'],
                                 approach_steps=staged['policy_switch_step'], policy_steps=staged['policy_steps']),
                     checkpoints=[], human_participated=False)
    for split in ('train', 'validation', 'test'):
        inventory['demonstration_episodes'][split] = sum(e['split'] == split for e in dataset['episodes'])
    all_seeds = set()
    for name, report in zip(names[1:], reports[1:]):
        commits = [json.loads(p.read_text()) for p in sorted((root / name / 'replay/commits').glob('*.json'))]
        seeds = {c['summary']['seed'] for c in commits}
        assert len(seeds) == len(commits) and not seeds.intersection(all_seeds)
        all_seeds |= seeds
        assert all(c['identity'] == expected for c in commits)
        counts = {key: sum(c['summary']['source_counts'][key] for c in commits)
                  for key in ('policy', 'scripted_expert', 'human')}
        assert counts['human'] == 0 and counts['scripted_expert'] == report['corrections']
        assert sum(counts.values()) == report['online_transitions']
        start, final = update_range(report)
        inventory['rounds'][name] = dict(episodes=len(commits), sources=counts,
            assisted_episodes=sum(c['summary']['correction_steps'] > 0 for c in commits),
            updates=final - start, start_update=start,
            standard={key: report['evaluation'][key] for key in ('count', 'successes', 'success_rate')},
            challenge={key: report['challenged'][key] for key in ('count', 'successes', 'success_rate')},
            actor_parameter_delta=report['actor_parameter_delta'],
            critic_parameter_delta=report['critic_parameter_delta'])
    for path in sorted(root.glob('*/checkpoints/step_*/state.msgpack')):
        inventory['checkpoints'].append(dict(path=str(path.relative_to(root)), bytes=path.stat().st_size,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    (root / 'artifact-index.json').write_text(json.dumps(inventory, indent=2) + '\n')
    print(json.dumps({k: v for k, v in inventory.items() if k not in ('identity', 'checkpoints')}, indent=2))
    print('Preserved checkpoints:', len(inventory['checkpoints']))


if __name__ == '__main__':
    main()
