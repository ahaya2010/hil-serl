#!/usr/bin/env python3
"""Calibrate a frozen classifier on fresh episodes, then evaluate test exactly once."""

import argparse
import json
import os
from pathlib import Path
import shutil

os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--data-manifest', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--evaluate-test', action='store_true')
    parser.add_argument('--use-declared-splits', action='store_true',
                        help='Use the exact training manifest validation/test splits; no split remapping.')
    parser.add_argument('--threshold-policy', choices=['max_recall', 'precision_first'], default='max_recall')
    args = parser.parse_args()
    from serl_launcher.utils.tensorflow_utils import configure_tensorflow_cpu
    configure_tensorflow_cpu()
    import jax
    import numpy as np
    from serl_launcher.networks.reward_classifier import create_classifier
    from serl_launcher.utils.classifier_data import ClassifierData, evaluation_metrics, select_threshold
    from serl_launcher.utils.offline_training import restore_snapshot, sha256, tree_equal, write_json

    metadata = json.loads((args.checkpoint / 'metadata.json').read_text())
    config = metadata['config']
    source = Path(config['data_manifest'])
    if sha256(source) != config['data_sha256']:
        raise ValueError('Original dataset provenance changed')
    original = json.loads((source.parent / 'manifest.json').read_text())
    if sha256(source.parent / 'manifest.json') != config['dataset_manifest_sha256']:
        raise ValueError('Original episode manifest provenance changed')
    fresh = json.loads((args.data_manifest.parent / 'manifest.json').read_text())
    if args.use_declared_splits and sha256(args.data_manifest) != config['data_sha256']:
        raise ValueError('Declared splits must use the exact original training manifest')
    if (not args.use_declared_splits and
            set(r['seed'] for r in original['episodes']) & set(r['seed'] for r in fresh['episodes'])):
        raise ValueError('Calibration/test seeds overlap original development dataset')
    for key in ('schema', 'task_version', 'config_sha256', 'model_source_sha256'):
        if original[key] != fresh[key]:
            raise ValueError(f'Task mismatch: {key}')
    args.run_dir.mkdir(parents=True, exist_ok=False)
    history = config.get('state_history', 0)
    history_kwargs = dict(state_history=history, history_period_s=config.get('history_period_s'),
                          history_interpolation=config.get('history_interpolation', 'linear'),
                          history_source=config.get('history_source', 'observations'))
    validation = ClassifierData(args.data_manifest, 'validation', **history_kwargs)
    sample = validation.observations(slice(0, 1))
    template = create_classifier(jax.random.PRNGKey(0), sample, config['image_keys'],
                                 proprioception=config.get('proprioception'),
                                 dropout_rate=config.get('classifier_dropout',.1),
                                 learning_rate=config.get('learning_rate',1e-4),decay_steps=config.get('decay_steps',0))
    state, _ = restore_snapshot(args.checkpoint, template)

    @jax.jit
    def predict(observations):
        return jax.nn.sigmoid(state.apply_fn({'params': state.params}, observations, train=False)).reshape(-1)

    def evaluate(data, threshold=None):
        scores = np.concatenate([np.asarray(predict(data.observations(slice(i, i+128))))
                                 for i in range(0, len(data.labels), 128)])
        if threshold is None:
            threshold, rule = select_threshold(data.labels, scores, data.providers, args.threshold_policy)
        else:
            rule = None
        metrics = evaluation_metrics(data, scores, threshold)
        np.savez_compressed(args.run_dir / f'{data.summary["split"]}_predictions.npz',
                            scores=scores, labels=data.labels, episodes=data.episodes,
                            observation_indices=data.frame_indices)
        return metrics, threshold, rule

    validation_report, threshold, rule = evaluate(validation)
    checkpoint = args.run_dir / 'checkpoints' / args.checkpoint.name
    checkpoint.parent.mkdir()
    shutil.copytree(args.checkpoint, checkpoint)
    restored, _ = restore_snapshot(checkpoint, template)
    if not tree_equal(state, restored):
        raise AssertionError('Published classifier restoration differs')
    selection = {'checkpoint': str(checkpoint.resolve()), 'state_sha256': sha256(checkpoint / 'state.msgpack'),
                 'threshold': threshold, 'threshold_rule': rule,
                 'checkpoint_selection': 'frozen development checkpoint; no fitting on fresh dataset',
                 'validation_gate': validation_report['quality_gate']}
    write_json(args.run_dir / 'selection.json', selection)
    report = {'status': 'passed', 'selection': selection, 'validation': validation_report,
              'validation_data': validation.summary, 'input_version': config.get('input_version', 'rgb-v1'),
              'source_checkpoint': str(args.checkpoint.resolve()),
              'fresh_manifest': str(args.data_manifest.resolve()),
              'fresh_manifest_sha256': sha256(args.data_manifest),
              'split_protocol': 'original declared splits' if args.use_declared_splits else 'fresh episodes',
              'checkpoint_complete_tree_equal': True, 'learned_reward_ready': False}
    if history:
        # Diagnostic only: replace the past by copies of the current state.
        # Never used for fitting, checkpoint selection, or threshold selection.
        ablated = []
        for i in range(0, len(validation.labels), 128):
            observations = validation.observations(slice(i, i+128))
            observations['state'] = np.repeat(observations['state'][:, -1:, :], history, axis=1)
            ablated.append(np.asarray(predict(observations)))
        report['validation_repeated_current_state_ablation'] = evaluation_metrics(
            validation, np.concatenate(ablated), threshold)
    if args.evaluate_test and validation_report['quality_gate']:
        # The immutable selection is on disk before any held-out test frame is read.
        test = ClassifierData(args.data_manifest, 'test', **history_kwargs)
        report['test'], _, _ = evaluate(test, threshold)
        report['test_data'] = test.summary
        report['learned_reward_ready'] = report['test']['quality_gate']
    write_json(args.run_dir / 'report.json', report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
