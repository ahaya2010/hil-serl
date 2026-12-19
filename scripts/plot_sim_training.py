#!/usr/bin/env python3
"""Publish offline training curves, calibrated test metrics and false-positive images."""

import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--classifier-run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image, ImageDraw
    from nubelax_sim.episode_data import load_episode
    args.output.mkdir(parents=True, exist_ok=False)
    report = json.loads((args.classifier_run / 'report.json').read_text())
    records = [json.loads(line) for line in (args.classifier_run / 'metrics.jsonl').read_text().splitlines()]
    fig, axes = plt.subplots(1,3,figsize=(14,4))
    axes[0].plot([r['step'] for r in records],[r['train_bce'] for r in records],label='train balanced batch BCE')
    axes[0].plot([r['step'] for r in records],[r['validation_balanced_bce'] for r in records],label='validation balanced BCE')
    axes[0].set(xlabel='Cumulative optimizer updates',ylabel='BCE',title='Visual classifier');axes[0].legend(fontsize=8)
    for index, split in enumerate(('validation','test'),start=1):
        result=report[split]
        matrix=np.asarray(result['confusion_matrix'])
        axes[index].imshow(np.log1p(matrix),cmap='Blues')
        for row in range(2):
            for col in range(2):axes[index].text(col,row,str(matrix[row,col]),ha='center',va='center',
                    color='white' if np.log1p(matrix[row,col]) > np.log1p(matrix.max())*.55 else 'black')
        axes[index].set(xticks=[0,1],yticks=[0,1],xlabel='Predicted label',ylabel='True label',
                        title=f'{split}: P={result["precision"]:.3f}, R={result["recall"]:.3f}')
    fig.tight_layout();fig.savefig(args.output/'classifier-results.png',dpi=160);plt.close(fig)
    examples=report['test']['false_positives'][:8]
    if examples:
        canvas=Image.new('RGB',(512,160*len(examples)),'#252525');draw=ImageDraw.Draw(canvas)
        for row,item in enumerate(examples):
            data=load_episode(item['file']);index=item['observation_index']
            info=json.loads(str(data['infos_json']))[index]
            panels=np.concatenate([data['obs_'+k][index,0] for k in ('wrist_1','wrist_2')],axis=1)
            canvas.paste(Image.fromarray(panels).resize((256,128)),(0,row*160+26))
            draw.text((8,row*160+5),f'False positive: score={item["score"]:.4f} frame={index}',fill='white')
            draw.text((268,row*160+42),f'depth={info["geometry"]["depth_m"]*1000:.2f} mm\nhold={info["success_hold_s"]:.3f} s\ntrue succeed={info["succeed"]}',fill='white')
        canvas.save(args.output/'false-positives.png')
    print(args.output)


if __name__ == '__main__':
    main()
