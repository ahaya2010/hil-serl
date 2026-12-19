#!/usr/bin/env python3
"""Train the existing image classifier with episode splits and held-out calibration."""

import json
import os
from pathlib import Path
import time

os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
from serl_launcher.utils.tensorflow_utils import configure_tensorflow_cpu
configure_tensorflow_cpu()

import jax
import jax.numpy as jnp
import numpy as np
import optax
from absl import app, flags
from flax.core import freeze

from experiments.mappings import CONFIG_MAPPING
from serl_launcher.networks.reward_classifier import create_classifier
from serl_launcher.vision.data_augmentations import batched_random_crop
from serl_launcher.utils.offline_training import (parameter_delta, restore_snapshot, save_snapshot,
                                                   sha256, tree_equal, write_json)
from serl_launcher.utils.classifier_data import ClassifierData, select_threshold, evaluation_metrics

FLAGS = flags.FLAGS
flags.DEFINE_string('exp_name', None, 'Experiment configuration.')
flags.DEFINE_string('data_manifest', None, 'Explicit classifier_manifest.json with episode splits.')
flags.DEFINE_string('checkpoint_path', None, 'New run directory.')
flags.DEFINE_string('resume_from', None, 'Exact full-state snapshot directory.')
flags.DEFINE_integer('seed', 0, 'Model, augmentation and balanced sampler RNG seed.')
flags.DEFINE_integer('num_epochs', 150, 'Target total batch optimizer updates; NOT dataset passes.')
flags.DEFINE_integer('batch_size', 64, 'Balanced positive/negative batch size.')
flags.DEFINE_integer('validation_period', 50, 'Validate every N updates.')
flags.DEFINE_bool('evaluate_test', False, 'One-time test report after checkpoint/threshold selection.')
flags.DEFINE_integer('state_history', 0, 'Classifier-only past/current FR3 state frames; zero keeps the visual baseline.')
flags.DEFINE_float('history_period_s', 0., 'Causal time-resampling period; zero keeps frame-index history.')
flags.DEFINE_bool('precision_proprioception', False, 'Center/scale around training positive states for contact resolution.')
flags.DEFINE_enum('history_interpolation', 'linear', ['linear', 'hermite'], 'Position history interpolation.')
flags.DEFINE_float('proprio_position_scale', .0002, 'Positive-centered minimum position scale in metres.')
flags.DEFINE_bool('prefer_quality_gate', False, 'Prefer checkpoints passing validation gates, then minimum balanced BCE.')
flags.DEFINE_enum('history_source', 'observations', ['observations', 'controller_1khz'], 'Measured state history source.')
flags.DEFINE_bool('normalize_per_lag', False, 'Fit training positive state statistics separately at each history lag.')
flags.DEFINE_float('classifier_dropout', .1, 'Classifier dropout probability.')
flags.DEFINE_integer('decay_steps', 0, 'Optional cosine learning-rate decay steps.')


def main(_):
    if not all((FLAGS.exp_name, FLAGS.data_manifest, FLAGS.checkpoint_path)):
        raise ValueError('exp_name, data_manifest and checkpoint_path are required')
    if min(FLAGS.num_epochs, FLAGS.validation_period) < 1 or FLAGS.batch_size < 2:
        raise ValueError('Invalid training counts')
    if (FLAGS.state_history < 0 or FLAGS.history_period_s < 0 or FLAGS.proprio_position_scale <= 0 or
            ((FLAGS.history_period_s or FLAGS.precision_proprioception or FLAGS.normalize_per_lag) and not FLAGS.state_history) or
            (FLAGS.history_interpolation != 'linear' and not FLAGS.history_period_s) or
            (FLAGS.history_source == 'controller_1khz' and not FLAGS.history_period_s) or
            not 0 <= FLAGS.classifier_dropout < 1 or FLAGS.decay_steps < 0):
        raise ValueError('Invalid classifier state/history configuration')
    root = Path(FLAGS.checkpoint_path)
    root.mkdir(parents=True, exist_ok=False)
    config = CONFIG_MAPPING[FLAGS.exp_name]()
    data_path = Path(FLAGS.data_manifest)
    dataset_manifest = json.loads((data_path.parent / 'manifest.json').read_text())
    successes = sum(record['succeed'] for record in dataset_manifest['episodes'])
    failures = len(dataset_manifest['episodes']) - successes
    if successes < 300 or failures < 100:
        raise ValueError('P4 classifier dataset requires at least 300 success and 100 failure episodes')
    history_kwargs = dict(state_history=FLAGS.state_history, history_period_s=FLAGS.history_period_s or None,
                          history_interpolation=FLAGS.history_interpolation, history_source=FLAGS.history_source)
    if FLAGS.history_source == 'controller_1khz':
        history_kwargs['history_interpolation'] = 'exact'
    train = ClassifierData(data_path, 'train', training=True, **history_kwargs)
    validation = ClassifierData(data_path, 'validation', **history_kwargs)
    if train.summary['positive_episodes'] < 200 or train.summary['negative_frames'] < 1000:
        raise ValueError('P4 requires at least 200 independent positive and 1000 real negative training states')
    from serl_launcher.utils.proprioception import fit_proprioception, fit_reward_proprioception, fit_reward_history
    proprioception = fit_proprioception(train.images['state']) if FLAGS.state_history else None
    if FLAGS.precision_proprioception:
        proprioception = fit_reward_proprioception(train.images['state'], train.labels, FLAGS.proprio_position_scale)
    if FLAGS.normalize_per_lag:
        proprioception = fit_reward_history(train.images['state'], train.labels, FLAGS.proprio_position_scale)
    run_config = {'kind': 'classifier', 'exp_name': FLAGS.exp_name, 'seed': FLAGS.seed,
                  'batch_size': FLAGS.batch_size, 'image_keys': list(config.classifier_keys),
                  'data_manifest': str(data_path.resolve()), 'data_sha256': sha256(data_path),
                  'dataset_manifest_sha256': sha256(data_path.parent / 'manifest.json'),
                  'schema': dataset_manifest['schema'], 'task_version': dataset_manifest['task_version'],
                  'task_config_sha256': dataset_manifest['config_sha256'],
                  'model_source_sha256': dataset_manifest['model_source_sha256'],
                  'labels': 'same-observation task succeed, including hold/safety requirements',
                  'algorithm': 'original create_classifier, Adam 1e-4, balanced sigmoid BCE, crop padding 4'}
    if FLAGS.state_history:
        run_config.update(input_version='rgb-proprio-history-v1', state_history=FLAGS.state_history,
                          proprioception=proprioception)
        if FLAGS.history_period_s:
            run_config.update(input_version='rgb-proprio-time-history-v2', history_period_s=FLAGS.history_period_s)
            if FLAGS.history_interpolation == 'hermite':
                run_config.update(input_version='rgb-proprio-time-history-v3', history_interpolation='hermite')
            if FLAGS.history_source == 'controller_1khz':
                run_config.update(input_version='rgb-proprio-controller-history-v4', history_source='controller_1khz',
                                  history_interpolation='exact', sensor_rate_hz=1000)
    if FLAGS.prefer_quality_gate:
        run_config['checkpoint_selection'] = 'validation quality gate first, then minimum balanced BCE'
    if FLAGS.classifier_dropout != .1 or FLAGS.decay_steps:
        run_config.update(classifier_dropout=FLAGS.classifier_dropout, decay_steps=FLAGS.decay_steps,
                          learning_rate=1e-4, algorithm='balanced BCE, explicit dropout and cosine LR; image crop unchanged')
    write_json(root / 'config.json', run_config)
    write_json(root / 'observability.json', {'training_pairs': train.observability,
               'input_version': run_config.get('input_version', 'rgb-v1'),
               'limitation': ('single RGB frame has no explicit hold duration or external-force history'
                              if not FLAGS.state_history else
                              'causal measured-state history; no geometry, hold timer, succeed or done input; fixed L1 task only')})
    rng = np.random.default_rng(FLAGS.seed)
    key = jax.random.PRNGKey(FLAGS.seed)
    sample, _ = train.balanced_batch(rng, FLAGS.batch_size)
    key, init_key = jax.random.split(key)
    state = create_classifier(init_key, sample, config.classifier_keys, proprioception=proprioception,
                              dropout_rate=FLAGS.classifier_dropout, decay_steps=FLAGS.decay_steps)
    if FLAGS.resume_from:
        state, metadata = restore_snapshot(FLAGS.resume_from, state)
        if metadata['config'] != run_config:
            raise ValueError('Resume config/data differs')
        rng.bit_generator.state = metadata['data_rng']
        key = jnp.asarray(metadata['augmentation_rng'], dtype=jnp.uint32)
    first_step = int(state.step)
    if first_step >= FLAGS.num_epochs:
        raise ValueError('Target optimizer updates must exceed restored step')

    @jax.jit
    def train_step(current, observations, labels, random_key):
        crop_key, dropout_key = jax.random.split(random_key)
        observations = freeze({k: (batched_random_crop(v, crop_key, padding=4, num_batch_dims=2)
                                    if k in config.classifier_keys else v)
                               for k, v in observations.items()})
        def loss_fn(params):
            logits = current.apply_fn({'params': params}, observations,
                                      train=True, rngs={'dropout': dropout_key})
            return optax.sigmoid_binary_cross_entropy(logits, labels).mean()
        loss, grads = jax.value_and_grad(loss_fn)(current.params)
        return current.apply_gradients(grads=grads), loss

    @jax.jit
    def predict(params, observations):
        logits = state.apply_fn({'params': params}, observations, train=False)
        return jax.nn.sigmoid(logits).reshape(-1)

    def probabilities(current, data):
        values = []
        for start in range(0, len(data.labels), 128):
            values.append(np.asarray(predict(current.params, data.observations(slice(start, start+128)))))
        result = np.concatenate(values)
        if not np.isfinite(result).all():
            raise FloatingPointError('Nonfinite classifier prediction')
        return result

    best_loss, best_checkpoint, best_gate = float('inf'), None, False
    started = time.monotonic()
    print(f'Classifier data: train={train.summary}, validation={validation.summary}', flush=True)
    with open(root / 'metrics.jsonl', 'w') as metrics:
        for _ in range(first_step, FLAGS.num_epochs):
            observations, labels = train.balanced_batch(rng, FLAGS.batch_size)
            key, update_key = jax.random.split(key)
            state, loss = train_step(state, observations, labels, update_key)
            step = int(state.step)
            if not np.isfinite(float(loss)):
                raise FloatingPointError('Nonfinite classifier loss')
            if step % FLAGS.validation_period == 0 or step == FLAGS.num_epochs:
                scores = probabilities(state, validation)
                p = np.clip(scores, 1e-7, 1-1e-7)
                bce = -(validation.labels*np.log(p)+(1-validation.labels)*np.log(1-p))
                balanced_bce = .5 * (bce[validation.labels == 1].mean()+bce[validation.labels == 0].mean())
                candidate_threshold, _ = select_threshold(validation.labels, scores, validation.providers)
                candidate_report = evaluation_metrics(validation, scores, candidate_threshold)
                gate = candidate_report['quality_gate']
                snapshot = save_snapshot(root / 'checkpoints', state,
                                         {'config': run_config, 'data_rng': rng.bit_generator.state,
                                          'augmentation_rng': np.asarray(key).tolist()})
                better = balanced_bce < best_loss
                if FLAGS.prefer_quality_gate:
                    better = (gate and not best_gate) or (gate == best_gate and better)
                if better:
                    best_loss, best_checkpoint, best_gate = float(balanced_bce), snapshot, gate
                metrics.write(json.dumps({'step': step, 'train_bce': float(loss),
                              'validation_balanced_bce': float(balanced_bce),
                              'validation_quality_gate': gate, 'validation_by_provider': candidate_report['by_provider'],
                              'seconds': time.monotonic()-started})+'\n'); metrics.flush()
                print(f'Classifier update {step}: val balanced BCE={balanced_bce:.5f}, gate={gate}', flush=True)
    final_checkpoint = snapshot
    restored, _ = restore_snapshot(final_checkpoint, state)
    if not tree_equal(state, restored):
        raise AssertionError('Classifier model/optimizer restoration mismatch')
    np.testing.assert_array_equal(predict(state.params, sample), predict(restored.params, sample))
    check_obs, check_labels = train.balanced_batch(rng, FLAGS.batch_size)
    next_a, _ = train_step(state, check_obs, check_labels, key)
    next_b, _ = train_step(restored, check_obs, check_labels, key)
    jax.block_until_ready(next_b)
    delta = parameter_delta(state.params, next_b.params)
    if not tree_equal(next_a, next_b) or delta <= 0:
        raise AssertionError('Restored classifier next update mismatch')
    selected, _ = restore_snapshot(best_checkpoint, state)
    scores = probabilities(selected, validation)
    threshold, rule = select_threshold(validation.labels, scores, validation.providers)
    validation_report = evaluation_metrics(validation, scores, threshold)
    selection = {'checkpoint': str(best_checkpoint.resolve()), 'state_sha256': sha256(best_checkpoint/'state.msgpack'),
                 'threshold': threshold, 'threshold_rule': rule,
                 'checkpoint_selection': run_config.get('checkpoint_selection', 'minimum validation balanced BCE'),
                 'validation_gate': validation_report['quality_gate']}
    # Persist the model and threshold BEFORE reading test images/labels.
    write_json(root / 'selection.json', selection)
    np.savez_compressed(root / 'validation_predictions.npz', scores=scores, labels=validation.labels,
                        episodes=validation.episodes, observation_indices=validation.frame_indices)
    report = {'status': 'passed', 'devices': [d.device_kind for d in jax.devices()],
              'start_update': first_step, 'final_update': int(state.step), 'updates_this_run': int(state.step)-first_step,
              'train_data': train.summary, 'validation_data': validation.summary,
              'validation': validation_report, 'selection': selection,
              'final_checkpoint': str(final_checkpoint.resolve()),
              'checkpoint_complete_tree_equal': True, 'restored_prediction_exact': True,
              'restored_next_update_exact': True, 'next_update_parameter_max_delta': delta,
              'verification_clone_updates': 2}
    if FLAGS.evaluate_test:
        test = ClassifierData(data_path, 'test', **history_kwargs)
        test_scores = probabilities(selected, test)
        report['test_data'] = test.summary
        report['test'] = evaluation_metrics(test, test_scores, threshold)
        np.savez_compressed(root / 'test_predictions.npz', scores=test_scores, labels=test.labels,
                            episodes=test.episodes, observation_indices=test.frame_indices)
    report['learned_reward_ready'] = (validation_report['quality_gate'] and
                                      report.get('test', {}).get('quality_gate', False))
    report['seconds'] = time.monotonic()-started
    write_json(root / 'report.json', report)
    print(f'Classifier complete. Learned-reward ready: {report["learned_reward_ready"]}', flush=True)


if __name__ == '__main__':
    app.run(main)
