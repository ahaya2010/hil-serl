#!/usr/bin/env python3
"""Compare frozen-resolution classifier runs without deploying either model."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'serl_robot_infra'))
from luoshi_env.reward_inference import sequence_metrics
import numpy as np


def sequences(run, group, acceptance=None):
    path=run/(group+'-sequence-metrics.json')
    if path.exists():return json.loads(path.read_text())
    if group=='test':
        return list(json.loads((acceptance/'acceptance.json').read_text())['episodes'].values())
    rows=json.loads((run/'validation-predictions.json').read_text())['rows']
    return [sequence_metrics([r['probability'] for r in rows if r['episode_id']==eid],
                             [r['label']==1 for r in rows if r['episode_id']==eid])
            for eid in dict.fromkeys(r['episode_id'] for r in rows)]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline',type=Path,required=True)
    p.add_argument('--baseline-acceptance',type=Path,required=True)
    p.add_argument('--candidate',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    manifests=[json.loads((r/'dataset.json').read_text()) for r in (args.baseline,args.candidate)]
    for key in ('groups','effective_ranges','contract','commit_sha256','training_sampling','image_keys','counts'):
        if manifests[0][key]!=manifests[1][key]:raise ValueError('Comparison changed '+key)
    if sorted(manifests[0]['annotation_sha256'].values())!=sorted(manifests[1]['annotation_sha256'].values()):
        raise ValueError('Annotation contents differ')
    result={}
    for size,run in [(128,args.baseline),(224,args.candidate)]:
        report=json.loads((run/'report.json').read_text())
        selected=json.loads((Path(report['best_checkpoint'])/'metadata.json').read_text())['step']
        row=dict(best_step=selected,validation_bce=report['selected_validation_bce'],
                 checkpoint=report['best_checkpoint'],completed_step=report['completed_step'])
        for group in ('validation','test'):
            seq=sequences(run,group,args.baseline_acceptance)
            row[group]=dict(report[group],episodes=len(seq),positive_episodes=sum(x['positive_episode'] for x in seq),
                false_first_episodes=sum(x['false_first_trigger'] for x in seq),
                correct_first_episodes=sum(x['correct_first_trigger'] for x in seq),
                missed_positive_episodes=sum(x['positive_episode'] and x['first_trigger'] is None for x in seq))
        row['reward_ready']=(row['test']['fp']==0 and row['test']['correct_first_episodes']==row['test']['positive_episodes'] and row['test']['positive_episodes']>=2)
        if (run/'inference-timing.json').exists():row['inference_timing']=json.loads((run/'inference-timing.json').read_text())
        if size==128 and (args.output/'baseline-inference-timing.json').exists():
            row['inference_timing']=json.loads((args.output/'baseline-inference-timing.json').read_text())
        result[str(size)]=row
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'comparison.json').write_text(json.dumps(result,indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,3,figsize=(15,4))
    for size,run in [(128,args.baseline),(224,args.candidate)]:
        rows=json.loads((run/'curve-history.json').read_text())
        axs[0].plot([r['step'] for r in rows],[r['validation_bce'] for r in rows],label=str(size))
    axs[0].set(title='Validation BCE (lower is better)',xlabel='Optimizer updates',ylabel='BCE');axs[0].legend()
    for ax,group in zip(axs[1:],['validation','test']):
        x=np.arange(3)
        for size,offset in [('128',-.18),('224',.18)]:
            row=result[size][group]
            ax.bar(x+offset,[row[k] for k in ['correct_first_episodes','false_first_episodes','missed_positive_episodes']],width=.36,label=size)
        ax.set(xticks=x,xticklabels=['Correct first','False first','Missed positive'],ylabel='Episodes',title=group+' @ p > 0.85');ax.legend()
    fig.suptitle('D405 only: same crop, labels, split and 5k-update budget; 128 vs 224')
    fig.tight_layout();fig.savefig(args.output/'comparison.png',dpi=150);plt.close(fig)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
