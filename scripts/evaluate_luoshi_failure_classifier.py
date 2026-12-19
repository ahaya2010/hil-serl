#!/usr/bin/env python3
"""Evaluate a frozen visual reward model on operator-labelled failure episodes.

All observations in this diagnostic are negative by the user's f-label protocol.
No labels, model weights, SAC rewards, or source replay files are changed.
"""
import argparse
import csv
import html
import json
import os
from pathlib import Path

os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')

import cv2
import numpy as np

from luoshi_env.critic_failure_data import load_rows
from luoshi_env.episodes import file_hash
from luoshi_env.reward_inference import VisualInsertionModel, load_acceptance
from usb_insertion.recording import atomic_json


def negative_metrics(probabilities, threshold=.85):
    p = np.asarray(probabilities, dtype=np.float64)
    if p.ndim != 1 or not len(p) or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError('Invalid negative probabilities')
    fp = int((p > threshold).sum())
    return dict(observations=len(p), tn=len(p)-fp, fp=fp, tp=0, fn=0,
                accuracy=(len(p)-fp)/len(p), specificity=(len(p)-fp)/len(p),
                false_positive_rate=fp/len(p), positive_recall=None,
                positive_precision=0. if fp else None, f1=None, roc_auc=None,
                brier_score=float(np.mean(p*p)),
                negative_bce=float(-np.log(np.clip(1-p, 1e-7, 1)).mean()),
                probability_quantiles=dict(zip(['min','median','p90','p99','max'],
                    np.quantile(p, [0,.5,.9,.99,1]).tolist())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--acceptance', type=Path, required=True)
    parser.add_argument('--split', type=Path, required=True)
    parser.add_argument('--buffers', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out/'probabilities').mkdir()
    (out/'false-positive-images').mkdir()
    acceptance = load_acceptance(args.acceptance)
    classifier = VisualInsertionModel(acceptance['checkpoint'])
    dataset = json.loads(Path(acceptance['dataset_path']).read_text())
    seen_train = set(dataset['groups']['train'])
    seen_eval = set().union(*(set(ids) for k,ids in dataset['groups'].items() if k != 'train'))
    split = json.loads(args.split.read_text())
    ids = sorted(split['groups']['failure_train'] + split['groups']['failure_validation'])
    groups = {'all_failures':[], 'new_20261123':[], 'unseen_by_classifier_train_or_eval':[],
              'classifier_training_overlap':[], 'classifier_previous_evaluation_overlap':[]}
    entries, probabilities = [], {}
    with (out/'false-positive-steps.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=['episode','observation_index','preceding_action_step',
                                                   'probability','threshold'])
        writer.writeheader()
        for eid in ids:
            commit, rows = load_rows(args.buffers, eid, split['commit_sha256'][eid], classifier.task)
            if commit['final']['outcome'] != 'failure':
                raise ValueError('Not a failure')
            observations = [rows[0]['observations']] + [r['next_observations'] for r in rows]
            ps = []
            for start in range(0, len(observations), 32):
                chunk = observations[start:start+32]
                padded = chunk + [chunk[-1]] * (32-len(chunk))
                ps.extend(classifier.probabilities({k:np.stack([o[k] for o in padded])
                    for k in classifier.keys})[:len(chunk)].tolist())
            p = np.asarray(ps)
            probabilities[eid] = p
            np.savez_compressed(out/'probabilities'/(eid+'.npz'), probability=p,
                                label=np.zeros(len(p),dtype=np.uint8))
            hits = np.flatnonzero(p > .85)
            for index in hits:
                writer.writerow(dict(episode=eid, observation_index=int(index),
                    preceding_action_step=int(index)-1, probability=float(p[index]), threshold=.85))
            images = []
            if len(hits):
                for index in sorted({int(hits[0]), int(p.argmax())}):
                    name = f'{eid}-obs{index:06d}-p{p[index]:.6f}.png'
                    rgb = observations[index][classifier.keys[0]][0]
                    if not cv2.imwrite(str(out/'false-positive-images'/name), cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)):
                        raise OSError('Failed saving error image')
                    images.append(dict(observation_index=index, probability=float(p[index]),
                                       path='false-positive-images/'+name))
            oldgroup = ('classifier_training_overlap' if eid in seen_train else
                        'classifier_previous_evaluation_overlap' if eid in seen_eval else
                        'unseen_by_classifier_train_or_eval')
            groups['all_failures'].append(eid)
            groups[oldgroup].append(eid)
            if eid.startswith('online-20261123-'):
                groups['new_20261123'].append(eid)
            result = dict(episode=eid, provenance_group=oldgroup, steps=len(rows),
                metrics=negative_metrics(p), initial_false_positive=bool(p[0]>.85),
                any_false_trigger=bool(len(hits)),
                next_observation_false_trigger=bool(np.any(p[1:]>.85)),
                first_false_trigger_observation=int(hits[0]) if len(hits) else None,
                error_images=images)
            entries.append(result)
            atomic_json(out/'progress.json',dict(status='evaluating',episodes=len(entries),total=len(ids)))
            print(eid, result['metrics']['fp'], '/', len(p), flush=True)
    results = {}
    by_id = {r['episode']:r for r in entries}
    for name, eids in groups.items():
        if not eids:
            results[name] = dict(episodes=0)
            continue
        merged = np.concatenate([probabilities[eid] for eid in eids])
        results[name] = dict(episodes=len(eids), frame_metrics=negative_metrics(merged),
            episode_false_triggers=sum(by_id[eid]['any_false_trigger'] for eid in eids),
            episode_false_trigger_rate=np.mean([by_id[eid]['any_false_trigger'] for eid in eids]).item(),
            initial_false_positives=sum(by_id[eid]['initial_false_positive'] for eid in eids),
            next_observation_false_triggers=sum(by_id[eid]['next_observation_false_trigger'] for eid in eids))
    report = dict(status='completed', checkpoint=classifier.info, image_keys=classifier.keys,
        classifier_dataset_sha256=acceptance['dataset_sha256'], split_sha256=file_hash(args.split),
        label_protocol='User confirmed f episodes treated as all-negative observations for this test.',
        observation_protocol='Initial observation plus every transition next_observation (N+1); control-step images, not distinct native camera frames.',
        metric_limitations='Only negatives: accuracy equals specificity; positive recall, ROC AUC and meaningful balanced performance cannot be estimated. Reused old classifier data are separated.',
        threshold=.85, comparison='>', groups=results, episodes=entries,
        original_data_modified=False, trained=False)
    for eid in ids:
        if file_hash(args.buffers/'commits'/(eid+'.json')) != split['commit_sha256'][eid]:
            raise ValueError('Source commit changed during evaluation')
    atomic_json(out/'report.json',report)
    rows_html = ''.join('<tr><td>'+html.escape(r['episode'])+'</td><td>'+str(r['metrics']['fp'])+
        '/'+str(r['metrics']['observations'])+'</td><td>'+str(r['first_false_trigger_observation'])+'</td><td>'+
        ''.join('<a href="'+im['path']+'"><img width="256" src="'+im['path']+'"></a>' for im in r['error_images'])+'</td></tr>' for r in entries)
    (out/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>失败回合视觉奖励测试</title>'
        '<style>body{font-family:sans-serif}td{padding:8px;border-bottom:1px solid #ddd}img{image-rendering:pixelated}</style>'
        '<h1>失败回合视觉奖励测试</h1><p>阈值 p &gt; 0.85。按人工f将本次回合全部观测视为负类；'
        '只有负类，不能由此计算成功召回率或AUC。观测0是初始图，观测j对应动作步j−1后的图。</p>'
        '<p><a href="report.json">分组指标</a> · <a href="false-positive-steps.csv">全部误报步</a></p>'
        '<table><tr><th>回合</th><th>误报观测数</th><th>首次误报观测</th><th>首次/最高概率图片</th></tr>'+rows_html+'</table>')
    atomic_json(out/'progress.json',dict(status='completed',episodes=len(ids),total=len(ids)))
    print(json.dumps(results,ensure_ascii=False,indent=2),flush=True)


if __name__ == '__main__':
    main()
