#!/usr/bin/env python3
"""Offline output sensitivity to image occlusion, with proprioception held fixed."""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
import cv2
import jax
import numpy as np

from luoshi_env.critic_failure_data import load_rows, prepare_rows
from luoshi_env.episodes import file_hash
from luoshi_env.model_inputs import transform_observation
from luoshi_env.policies import create_agent
from serl_launcher.utils.offline_training import restore_snapshot


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--buffers', type=Path, required=True)
    p.add_argument('--checkpoints', type=Path, nargs=2, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    split = json.loads((args.source/'split.json').read_text())
    audit = json.loads((args.source/'data-audit.json').read_text())
    meta = json.loads((args.checkpoints[0]/'metadata.json').read_text())
    selected = []
    for e in [e for e in audit if e['group'] == 'demo_validation'][:3]:
        _, raw = load_rows(args.buffers, e['episode'], split['commit_sha256'][e['episode']], meta['contract'])
        rows = prepare_rows(raw, e['prefix'], split['training_ranges'], expert=True)
        for fraction in (.15, .65, 1.):
            selected.append(rows[min(len(rows)-1, int(fraction*(len(rows)-1)))])
    maps, records = [], []
    for checkpoint in args.checkpoints:
        metadata = json.loads((checkpoint/'metadata.json').read_text())
        model = create_agent(metadata['contract'], metadata['model'])
        state, _ = restore_snapshot(checkpoint, model.state)
        model = model.replace(state=state)
        if list(model.image_keys) != ['wrist_left'] or model.inputs.get('visual_history', 1) != 1:
            raise ValueError('This comparison requires current-frame wrist-only models')
        if metadata['model']['kind'] == 'bc':
            infer = jax.jit(lambda obs: model.agent.forward_policy(obs).mode())
        else:
            infer = jax.jit(lambda obs: model.agent.forward_policy(obs, train=False).mode())
        model_maps = []
        for row in selected:
            image = np.asarray(row['observations']['wrist_left'])[0]
            h, w = image.shape[:2]
            coords = [(y, x) for y in range(0, h-15, 8) for x in range(0, w-15, 8)]
            heatmaps = []
            for fill in ('blur', 'mean'):
                replacement = (cv2.GaussianBlur(image, (31,31), 0) if fill == 'blur'
                               else np.broadcast_to(image.mean((0,1)).astype(np.uint8), image.shape))
                variants = [image.copy()]
                for y, x in coords:
                    v = image.copy(); v[y:y+16,x:x+16] = replacement[y:y+16,x:x+16]
                    variants.append(v)
                outputs = []
                for start in range(0, len(variants), 32):
                    batch = variants[start:start+32]
                    count = len(batch); batch += [batch[-1]]*(32-count)
                    obs = dict(state=np.repeat(row['observations']['state'][None], 32, axis=0),
                               wrist_left=np.stack(batch)[:,None])
                    outputs.extend(np.asarray(infer(transform_observation(obs, model.inputs, model.image_keys)))[:count])
                outputs = np.asarray(outputs)
                scores = np.mean((outputs[1:]-outputs[0])**2, axis=-1)
                heat = np.zeros((h,w)); weights = np.zeros((h,w))
                for (y,x), score in zip(coords,scores):
                    heat[y:y+16,x:x+16] += score; weights[y:y+16,x:x+16] += 1
                heat /= np.maximum(weights,1)
                heatmaps.append(heat)
                records.append(dict(checkpoint=str(checkpoint.resolve()), episode=row['infos']['episode_id'],
                    step=row['infos']['step'], fill=fill, action=outputs[0].tolist(),
                    maximum_patch_mse=float(scores.max()), mean_patch_mse=float(scores.mean()),
                    peak_patch_yx=list(coords[int(scores.argmax())])))
            model_maps.append(heatmaps)
        maps.append(model_maps)
        del infer, model
        jax.clear_caches()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    maps = np.asarray(maps)
    np.savez_compressed(args.output/'sensitivity.npz', heatmaps=maps,
                        images=np.stack([r['observations']['wrist_left'][0] for r in selected]))
    for ep in range(3):
        fig, axes = plt.subplots(3,5,figsize=(15,9),constrained_layout=True)
        for stage in range(3):
            idx = ep*3+stage; image = selected[idx]['observations']['wrist_left'][0]
            axes[stage,0].imshow(image)
            axes[stage,0].set_title(f'Input, original step {selected[idx]["infos"]["step"]}')
            for m in range(2):
                for f in range(2):
                    ax = axes[stage,1+2*m+f]; heat = maps[m,idx,f]
                    # Shared color scale between the two policies for this frame and fill method.
                    vmax = max(float(maps[:,idx,f].max()), 1e-12)
                    ax.imshow(image); im = ax.imshow(heat,cmap='inferno',alpha=.65,vmin=0,vmax=vmax)
                    ax.set_title(f'{["BC5500","SAC BC10 / 50000"][m]} / {["blur","mean"][f]}')
                    fig.colorbar(im,ax=ax,shrink=.65,format='%.1e')
            for ax in axes[stage]: ax.axis('off')
        fig.suptitle('Policy output occlusion sensitivity (action MSE); not semantic recognition\n'+selected[ep*3]['infos']['episode_id'])
        fig.savefig(args.output/f'episode-{ep+1}.png',dpi=150);plt.close(fig)
    report = dict(method='16x16 occlusion, stride 8; blur and image-mean fills; deterministic action MSE; fixed proprioception',
        selected_frames=[dict(episode=r['infos']['episode_id'],step=r['infos']['step']) for r in selected],
        checkpoints=[dict(path=str(c.resolve()),sha256=file_hash(c/'state.msgpack')) for c in args.checkpoints],
        records=records, hardware_used=False,
        limitation='Sensitivity is not a socket detector, attention probability or proof of semantic recognition.')
    (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    (args.output/'index.html').write_text('<!doctype html><meta charset="utf-8"><h1>Policy 图像遮挡敏感性</h1><p>固定机器人状态。颜色是遮挡后动作改变的 MSE，不是 USB 识别概率；两种遮挡填充用于对照。</p>'+''.join(f'<img style="width:100%" src="episode-{i}.png">' for i in (1,2,3)))
    print(args.output)


if __name__ == '__main__':
    main()
