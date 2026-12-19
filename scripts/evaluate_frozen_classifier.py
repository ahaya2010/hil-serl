#!/usr/bin/env python3
"""Qualify a frozen candidate using fresh script data and independent policy rollouts."""

import argparse
import json
import os
from pathlib import Path
import shutil

os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate-run', type=Path, required=True)
    parser.add_argument('--data-manifest', type=Path, required=True)
    parser.add_argument('--integration-report', type=Path, action='append', required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    args = parser.parse_args()
    from serl_launcher.utils.tensorflow_utils import configure_tensorflow_cpu
    configure_tensorflow_cpu()
    import jax
    import numpy as np
    from serl_launcher.networks.reward_classifier import create_classifier
    from serl_launcher.utils.classifier_data import ClassifierData, evaluation_metrics, rates
    from serl_launcher.utils.offline_training import restore_snapshot, sha256, write_json

    candidate = json.loads((args.candidate_run/'report.json').read_text())
    selection = json.loads((args.candidate_run/'selection.json').read_text())
    if not candidate['validation']['quality_gate'] or candidate['selection'] != selection:
        raise ValueError('Candidate validation or frozen selection is invalid')
    checkpoint = Path(selection['checkpoint'])
    metadata = json.loads((checkpoint/'metadata.json').read_text())
    config = metadata['config']
    if sha256(checkpoint/'state.msgpack') != selection['state_sha256']:
        raise ValueError('Candidate weights changed')
    original_path = Path(config['data_manifest']).parent/'manifest.json'
    if sha256(original_path) != config['dataset_manifest_sha256']:
        raise ValueError('Training dataset provenance changed')
    original = json.loads(original_path.read_text())
    fresh = json.loads((args.data_manifest.parent/'manifest.json').read_text())
    if fresh['status'] != 'passed':
        raise ValueError('Fresh dataset is incomplete')
    old_seeds = {r['seed'] for r in original['episodes']}
    fresh_seeds = {r['seed'] for r in fresh['episodes']}
    if old_seeds & fresh_seeds:
        raise ValueError('Fresh test seeds overlap development data')
    for key in ('schema', 'task_version', 'config_sha256', 'model_source_sha256'):
        if original[key] != fresh[key]:
            raise ValueError(f'Task provenance mismatch: {key}')

    counts = np.zeros(4, int)
    grouped, episodes, disagreements, sources = [], [], [], []
    seen, policy_ids = set(), set()
    for path in args.integration_report:
        report = json.loads(path.read_text())
        if (report['status'] != 'passed' or report['classifier_model_id'] != selection['state_sha256'] or
                report['classifier_threshold'] != selection['threshold'] or
                len(report['episodes']) != len(report['seeds'])):
            raise ValueError('Incomplete or incompatible policy evaluation')
        seeds = set(report['seeds'])
        if len(seeds) != len(report['seeds']) or seeds & (seen | old_seeds | fresh_seeds):
            raise ValueError('Policy test seeds overlap another split or shard')
        seen.update(seeds)
        policy_ids.add(report['checkpoint_sha256'])
        shard_counts = np.array([report['classifier_frame_metrics'][k] for k in ('tp','fp','fn','tn')])
        counts += shard_counts
        for episode in report['episodes']:
            errors = [r for r in report['classifier_disagreements'] if r['seed'] == episode['seed']]
            fp = sum(not r['succeed'] for r in errors)
            fn = sum(r['succeed'] for r in errors)
            tp = int(episode['succeed'])-fn
            grouped.append([tp,fp,fn,episode['steps']+1-tp-fp-fn])
        episodes.extend(report['episodes'])
        disagreements.extend(report['classifier_disagreements'])
        sources.append({'path': str(path.resolve()), 'sha256': sha256(path)})
    grouped = np.asarray(grouped)
    if len(policy_ids) != 1 or not np.array_equal(grouped.sum(0), counts) or np.any(grouped < 0):
        raise ValueError('Policy weights or per-episode confusion accounting differs')
    integration = rates(counts)
    integration.update(episodes=len(episodes), frames=int(counts.sum()),
                       success_rate=sum(r['succeed'] for r in episodes)/len(episodes),
                       sources=sources, disagreements=disagreements)
    bootstrap = grouped[np.random.default_rng(0).integers(len(grouped), size=(1000,len(grouped)))].sum(1)
    integration['episode_cluster_bootstrap_95ci'] = {
        'precision': np.quantile(bootstrap[:,0]/np.maximum(bootstrap[:,0]+bootstrap[:,1],1),[.025,.975]).tolist(),
        'recall': np.quantile(bootstrap[:,0]/np.maximum(bootstrap[:,0]+bootstrap[:,2],1),[.025,.975]).tolist()}
    integration['quality_gate'] = (integration['precision'] >= .98 and integration['recall'] >= .9 and
                                    integration['success_rate'] >= .9)

    args.run_dir.mkdir(parents=True, exist_ok=False)
    published = args.run_dir/'checkpoints'/checkpoint.name
    published.parent.mkdir()
    shutil.copytree(checkpoint, published)
    selection = dict(selection, checkpoint=str(published.resolve()))
    # No calibration here: persist the pre-existing choice before opening test frames.
    write_json(args.run_dir/'selection.json', selection)
    test = ClassifierData(args.data_manifest, 'test', state_history=config.get('state_history',0),
                          history_period_s=config.get('history_period_s'),
                          history_interpolation=config.get('history_interpolation','linear'),
                          history_source=config.get('history_source','observations'))
    template = create_classifier(jax.random.PRNGKey(0), test.observations(slice(0,1)), config['image_keys'],
                                 proprioception=config.get('proprioception'),
                                 dropout_rate=config.get('classifier_dropout',.1),
                                 learning_rate=config.get('learning_rate',1e-4),decay_steps=config.get('decay_steps',0))
    state, _ = restore_snapshot(published, template)

    @jax.jit
    def predict(observations):
        return jax.nn.sigmoid(state.apply_fn({'params':state.params},observations,train=False)).reshape(-1)

    scores = np.concatenate([np.asarray(predict(test.observations(slice(i,i+128))))
                             for i in range(0,len(test.labels),128)])
    result = evaluation_metrics(test, scores, selection['threshold'])
    np.savez_compressed(args.run_dir/'test_predictions.npz', scores=scores, labels=test.labels,
                        episodes=test.episodes, observation_indices=test.frame_indices)
    report = {'status':'passed','selection':selection,'validation':candidate['validation'],
              'test':result,'test_data':test.summary,'integration':integration,
              'candidate_report_sha256':sha256(args.candidate_run/'report.json'),
              'test_manifest':str(args.data_manifest.resolve()),'test_manifest_sha256':sha256(args.data_manifest),
              'input_version':config.get('input_version','rgb-v1'),
              'selection_frozen_before_fresh_tests':True,
              'learned_reward_ready':result['quality_gate'] and integration['quality_gate']}
    write_json(args.run_dir/'report.json', report)
    print(json.dumps(report,indent=2),flush=True)


if __name__ == '__main__':
    main()
