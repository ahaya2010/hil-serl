#!/usr/bin/env python3
"""Compare completed frozen/unfrozen ResNet SAC factorials and verify updates."""
import argparse
import json
from pathlib import Path

from flax import serialization
from flax.traverse_util import flatten_dict
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from summarize_luoshi_sigma_bc_factorial import GROUPS, read_json


def backbone(checkpoint, field='params'):
    state = serialization.msgpack_restore((checkpoint/'state.msgpack').read_bytes())
    return {path: value for path, value in flatten_dict(state[field]).items()
            if 'pretrained_encoder' in path}


def changes(before, after):
    assert before.keys() == after.keys() and before
    squared, base_squared, maximum, changed, count = 0., 0., 0., 0, 0
    for key, a in before.items():
        b = after[key]
        delta = b.astype(np.float64)-a
        squared += float(np.square(delta).sum())
        base_squared += float(np.square(a.astype(np.float64)).sum())
        maximum = max(maximum, float(np.abs(delta).max()))
        changed += int(np.count_nonzero(delta))
        count += a.size
    return dict(parameters=count, changed_parameters=changed,
                changed_fraction=changed/count, rms_delta=(squared/count)**.5,
                max_abs_delta=maximum, relative_l2=(squared/base_squared)**.5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frozen', type=Path, required=True)
    parser.add_argument('--unfrozen', type=Path, required=True)
    args = parser.parse_args()
    old, new = read_json(args.frozen/'four-way-summary.json'), read_json(args.unfrozen/'four-way-summary.json')
    evidence = {}
    fig, axes = plt.subplots(2, 3, figsize=(18, 9), constrained_layout=True)
    metrics = (
        ('actor_mse', 'Action MSE (lower better)'),
        ('online_gap', 'Online positive Q-gap: frames (%)'),
        ('target_gap', 'Target positive Q-gap: frames (%)'),
        ('failure_q', 'Zero-reward validation terminal Q (target 0)'),
        ('abs_action', 'Mean absolute deterministic action'),
        ('sigma', 'Pre-tanh sigma mean'),
    )
    rows = ''
    for letter, name, _, _, _ in GROUPS:
        checks = []
        for root, trainable in ((args.frozen, False), (args.unfrozen, True)):
            cp = root/name/'training/checkpoints'
            start = read_json(cp/'step_00000000/metadata.json')
            end = read_json(cp/'step_00002000/metadata.json')
            assert end['model']['sac'].get('train_resnet', False) == trainable
            delta = changes(backbone(cp/'step_00000000'), backbone(cp/'step_00002000'))
            target_delta = changes(backbone(cp/'step_00000000', 'target_params'),
                                   backbone(cp/'step_00002000', 'target_params'))
            assert (delta['max_abs_delta'] > 0) == trainable
            # Frozen target may have tiny float32 Polyak roundoff, even when
            # its online source has not changed. Only check a real update here.
            if trainable:
                assert target_delta['max_abs_delta'] > 1e-6
            evidence.setdefault(letter, {})['unfrozen' if trainable else 'frozen'] = dict(
                backbone=delta, target_backbone=target_delta,
                initial_state_sha256=start['state_sha256'])
            checks.append((start, end))
        assert checks[0][0]['state_sha256'] == checks[1][0]['state_sha256']
        for key in ('training_data', 'partition_split', 'data_rng', 'sampling', 'insertion_manifest_sha256'):
            assert checks[0][1][key] == checks[1][1][key], key
        s = old[letter]['final']; t = new[letter]['final']
        assert s['episode_boundaries'] == t['episode_boundaries']
        evidence[letter]['mse_relative_change'] = t['metrics']['actor_mse']['mean']/s['metrics']['actor_mse']['mean']-1
        rows += (f'<tr><td>{letter}</td><td>{s["metrics"]["actor_mse"]["mean"]:.6f} → {t["metrics"]["actor_mse"]["mean"]:.6f}</td>'
                 f'<td>{evidence[letter]["mse_relative_change"]:+.2%}</td>'
                 f'<td>{s["metrics"]["online_gap"]["positive_fraction"]:.2%} → {t["metrics"]["online_gap"]["positive_fraction"]:.2%}</td>'
                 f'<td>{old[letter]["failure_terminal"]["q_mean"]:.6f} → {new[letter]["failure_terminal"]["q_mean"]:.6f}</td>'
                 f'<td>{s["std_mean"]:.6f} → {t["std_mean"]:.6f}</td></tr>')
    for ax, (key, title) in zip(axes.flat, metrics):
        for offset, (summary, label) in enumerate(((old, 'Frozen'), (new, 'Unfrozen'))):
            values = []
            for letter, *_ in GROUPS:
                item = summary[letter]; final = item['final']
                if key == 'actor_mse':
                    value = final['metrics'][key]['mean']
                elif key.endswith('gap'):
                    value = 100*final['metrics'][key]['positive_fraction']
                elif key == 'failure_q':
                    value = item['failure_terminal']['q_mean']
                else:
                    value = final['std_mean' if key == 'sigma' else 'mean_abs_action']
                values.append(value)
            ax.bar(np.arange(4)+(offset-.5)*.36, values, width=.36, label=label)
        ax.set(title=title, xticks=np.arange(4), xticklabels=['A','B','C','D'])
        ax.grid(axis='y', alpha=.2); ax.legend()
        if key in ('actor_mse', 'sigma'):
            ax.set_yscale('log')
    fig.savefig(args.unfrozen/'frozen-vs-unfrozen.png', dpi=140); plt.close(fig)
    (args.unfrozen/'backbone-update-evidence.json').write_text(json.dumps(evidence, indent=2)+'\n')
    (args.unfrozen/'index.html').write_text('<!doctype html><meta charset="utf-8"><style>body{font:17px sans-serif;margin:24px;line-height:1.6}td,th{padding:8px;border:1px solid #ddd}table{border-collapse:collapse}img{max-width:100%}</style>'
        '<h1>ResNet解冻：四组与冻结版逐项对比</h1><p>箭头左为冻结主干，右为解冻主干。每组均1000 learner steps、相同初始化权重/冻结数据/采样种子、α固定0.01、Actor/Critic学习率1e-6。新增训练4905792个主干参数；仍由Critic更新共享视觉特征，未改变Actor梯度路径。</p>'
        '<p>A：可学习σ无BC；B：可学习σ+BC10；C：固定σ=0.0001无BC；D：固定σ=0.0001+BC10。</p>'
        '<table><tr><th>组</th><th>动作MSE ↓</th><th>MSE相对变化</th><th>Online正Q差比例 ↑</th><th>零奖励验证终局Q→0</th><th>平均σ</th></tr>'+rows+'</table>'
        '<img src="frozen-vs-unfrozen.png"><p>同一3365帧验证集；零奖励终局仅7条、沿用视觉奖励，不代表全部人工失败。纯-Z候选Q排序不能证明所有动作的价值正确；离线MSE也不等于真机成功率。单种子结果，无统计显著性结论。</p>'
        '<p><a href="four-way.html">解冻版四组训练曲线与逐帧三图</a> · '
        f'<a href="../{args.frozen.name}/four-way.html">冻结版四组</a> · '
        '<a href="backbone-update-evidence.json">主干/target实际参数变化与一致性核验</a> · <a href="commands.json">训练命令</a></p>'
        '<p>原数据、在线Learner、真机采集配置未改动，本实验未发布参数。</p>')
    print(json.dumps(evidence, indent=2))


if __name__ == '__main__':
    main()
