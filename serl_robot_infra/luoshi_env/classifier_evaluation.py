"""Export held-out frame predictions and every error image without relabelling data."""
import csv
import html
import json
from pathlib import Path

import numpy as np

from .visual_reward_training import binary_metrics
from usb_insertion.recording import atomic_json


def export_test_errors(output, probabilities, labels, episode_ids, steps, images,
                       threshold, *, checkpoint, runs):
    import cv2
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    prob, labels = np.asarray(probabilities), np.asarray(labels)
    if (prob.ndim != 1 or labels.shape != prob.shape or len(episode_ids) != len(prob)
            or len(steps) != len(prob) or not np.isfinite(prob).all()
            or np.any((prob < 0) | (prob > 1)) or not np.isin(labels, [0, 1]).all()
            or any(len(value) != len(prob) for value in images.values())):
        raise ValueError('Invalid test prediction arrays')
    rows, errors, panels = [], [], []
    for index, (eid, step, label, p) in enumerate(zip(episode_ids, steps, labels, prob)):
        if Path(eid).name != eid or any(Path(k).name != k for k in images):
            raise ValueError('Invalid image path component')
        prediction = int(p > threshold)
        kind = ('false_positive' if prediction else 'false_negative') if prediction != label else ''
        row = dict(episode_id=eid, step=int(step), label=int(label), prediction=prediction,
                   probability=float(p), error_type=kind)
        rows.append(row)
        if not kind:
            continue
        links = {}
        for camera, values in images.items():
            rgb = np.asarray(values[index])
            if rgb.ndim == 4 and rgb.shape[0] == 1:
                rgb = rgb[0]
            if rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
                raise ValueError('Error image must be actual uint8 RGB model input')
            relative = Path('images') / eid / f'{step:06d}-{camera}.png'
            path = output / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
                raise OSError('Cannot save test image')
            links[camera] = relative.as_posix()
        error = dict(row, images=links, source_step=str(Path(runs[eid])/'episode'/f'step-{step:06d}.npz'))
        # Keep original recording time if available, rather than assuming a perfect 20Hz clock.
        source = Path(error['source_step'])
        if source.is_file():
            with np.load(source, allow_pickle=False) as frame:
                meta = json.loads(str(frame['metadata_json']))
            error['observation_monotonic_ns'] = meta['observation_timing']['cutoff_monotonic_ns']
        errors.append(error)
        pictures = ''.join(f'<figure><img loading="lazy" src="{html.escape(path)}"><figcaption>{html.escape(camera)}</figcaption></figure>'
                           for camera, path in links.items())
        panels.append(f'<article><h3>{html.escape(eid)} · step {step} · {kind}</h3>'
                      f'<p>label={int(label)} prediction={prediction} p={p:.6f}</p>{pictures}</article>')
    metrics = binary_metrics(prob, labels, threshold)
    per_episode = []
    ids = np.asarray(episode_ids)
    for eid in dict.fromkeys(episode_ids):
        mask = ids == eid
        per_episode.append(dict(episode_id=eid, frames=int(mask.sum()), **binary_metrics(prob[mask], labels[mask], threshold)))
    summary = dict(checkpoint=checkpoint, threshold=threshold, comparison='>', frames=len(rows),
                   error_frames=len(errors), episodes=len(per_episode), metrics=metrics,
                   majority_negative_accuracy=float(np.mean(labels == 0)),
                   episode_macro_accuracy=float(np.mean([e['accuracy'] for e in per_episode])),
                   per_episode=per_episode, image_type='lossless actual classifier RGB input',
                   step_numbering='original zero-based recording steps',test_used_for_selection=False)
    atomic_json(output/'summary.json', summary)
    atomic_json(output/'predictions.json', rows)
    atomic_json(output/'errors.json', errors)
    for name, values in [('predictions.csv', rows), ('errors.csv', errors)]:
        with (output/name).open('w', newline='') as handle:
            columns = ['episode_id','step','label','prediction','probability','error_type']
            if name == 'errors.csv': columns += ['source_step','observation_monotonic_ns','images']
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            for row in values:
                writer.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,dict) else v for k,v in row.items()})
    (output/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Test classification errors</title>'
        '<style>body{font:16px system-ui;max-width:1000px;margin:30px auto}article{border-top:1px solid #bbb;padding:12px}figure{display:inline-block}img{width:256px;image-rendering:pixelated}</style>'
        f'<h1>测试集误判图片</h1><p>accuracy={metrics["accuracy"]:.4%}; FP={metrics["fp"]}; FN={metrics["fn"]}; p &gt; {threshold}</p>'
        '<p>原始步号；图片为模型实际输入（无损PNG），页面放大展示。误报FP：未插入却判成功；漏报FN：已插入却未判成功。</p>'
        + (''.join(panels) or '<p>没有误判帧。</p>'))
    return summary
