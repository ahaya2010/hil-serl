#!/usr/bin/env python3
"""Plot and inventory the completed tabletop experiment from recorded results."""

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

    bc, sac, challenge = [read(name + '/report.json') for name in ('bc', 'hil-final', 'bc-challenged')]
    dataset, physics = read('dataset/manifest.json'), read('physics.json')
    assert bc['status'] == sac['status'] == physics['status'] == 'passed'
    assert bc['identity'] == sac['identity'] == dataset['identity'] == physics['identity']
    metrics = bc['metrics']
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout='constrained')
    axes[0].semilogy([m['step'] for m in metrics], [m['normalized_action_mse'] for m in metrics],
                    marker='o', ms=3, color='#227d96')
    axes[0].set(xlabel='BC optimizer updates', ylabel='Validation action MSE',
                title='Three RGB cameras + 105D state / six active actions')
    axes[0].grid(alpha=.2)
    for offset, values, label, color in [(-.18, [bc['evaluation'], sac['evaluation']], 'Standard (20 trials)', '#227d96'),
                                        (.18, [challenge, sac['challenged']], '2x reset (10 trials)', '#d9822b')]:
        bars = axes[1].bar(np.arange(2) + offset, [r['success_rate'] for r in values],
                           width=.34, color=color, label=label)
        for bar, result in zip(bars, values):
            axes[1].text(bar.get_x()+bar.get_width()/2, bar.get_height()+.02,
                         f"{result['successes']}/{result['count']}", ha='center')
    axes[1].set(xticks=[0, 1], xticklabels=['BC 1600', 'SAC 400'], ylim=(0, 1.3),
                ylabel='Autonomous success rate', title='No intervention during evaluation')
    axes[1].legend(loc='upper center', fontsize=8)
    fig.suptitle('AR5 pedestal / socket on 72 cm table / approximate preheld tools / small sample')
    fig.savefig(root / 'training-results.png', dpi=160)
    plt.close(fig)

    with np.load(root / 'hil-final/replay/buffer/online-5000.npz') as arrays:
        times = np.arange(len(arrays['actions'])) * .05
        active = arrays['sources'] == 1
        assert active.any() and (~active).any()
        fig, axes = plt.subplots(3, 1, figsize=(10, 6), sharex=True, layout='constrained')
        axes[0].plot(times, arrays['geometry'][:, 0] * 1000)
        axes[0].axhspan(12, 19, color='green', alpha=.1)
        axes[0].set_ylabel('Depth (mm)')
        axes[1].plot(times, arrays['geometry'][:, 1] * 1000)
        axes[1].axhline(.6, ls='--', color='gray')
        axes[1].set_ylabel('Lateral error (mm)')
        axes[2].plot(times, np.linalg.norm(arrays['actions'], axis=1), label='Executed action')
        axes[2].plot(times, np.linalg.norm(arrays['proposed_actions'], axis=1), label='Policy proposal', alpha=.7)
        axes[2].set(xlabel='Simulation time (s)', ylabel='Action norm')
        axes[2].legend()
        for ax in axes:
            ax.axvspan(times[active][0], times[-1], color='#e08a27', alpha=.15)
            ax.grid(alpha=.2)
        fig.suptitle('Episode 5000: policy -> scripted correction (orange) -> success; no human')
        fig.savefig(root / 'takeover-trace.png', dpi=160)
        plt.close(fig)

    commits = [json.loads(p.read_text()) for p in sorted((root / 'hil-final/replay/commits').glob('*.json'))]
    inventory = dict(identity=bc['identity'], demonstration_transitions=dataset['counts'],
        online_episodes=len(commits), assisted_episodes=sum(c['summary']['correction_steps'] > 0 for c in commits),
        sources={k: sum(c['summary']['source_counts'][k] for c in commits)
                 for k in ('policy', 'scripted_expert', 'human')},
        bc_best=bc['best_checkpoint'], sac_final=sac['checkpoint'], checkpoints=[])
    for path in sorted(root.glob('*/checkpoints/step_*/state.msgpack')):
        inventory['checkpoints'].append(dict(path=str(path.relative_to(root)), bytes=path.stat().st_size,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    (root / 'artifact-index.json').write_text(json.dumps(inventory, indent=2) + '\n')
    print(json.dumps({k: v for k, v in inventory.items() if k not in ('identity', 'checkpoints')}, indent=2))
    print('Preserved checkpoint count:', len(inventory['checkpoints']))


if __name__ == '__main__':
    main()
