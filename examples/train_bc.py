#!/usr/bin/env python3
"""Behavior cloning with explicit train/validation data and complete recovery."""

import json
import os
from pathlib import Path
import time

os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
from serl_launcher.utils.tensorflow_utils import configure_tensorflow_cpu
configure_tensorflow_cpu()

import jax
import numpy as np
from absl import app, flags

from experiments.mappings import CONFIG_MAPPING
from serl_launcher.data.memory_efficient_replay_buffer import MemoryEfficientReplayBuffer
from serl_launcher.utils.launcher import make_bc_agent, make_wandb_logger
from serl_launcher.utils.offline_training import (
    bc_validation, check_disjoint, collate, load_demonstrations, parameter_delta,
    restore_snapshot, save_snapshot, tree_equal, write_json, initialize_parameters, sha256,
)

FLAGS = flags.FLAGS
flags.DEFINE_string('exp_name', None, 'Experiment configuration name.')
flags.DEFINE_integer('seed', 42, 'Model and data sampling seed.')
flags.DEFINE_string('ip', 'localhost', 'Legacy unused learner address.')
flags.DEFINE_string('demo_path', None, 'Explicit training transition pickle; no globbing.')
flags.DEFINE_string('validation_path', None, 'Disjoint validation transition pickle.')
flags.DEFINE_string('bc_checkpoint_path', None, 'New run directory for snapshots and reports.')
flags.DEFINE_string('resume_from', None, 'Exact step_XXXXXXXX snapshot directory.')
flags.DEFINE_string('run_identity_path', None, 'Optional launcher provenance JSON copied before training/checkpoint writes.')
flags.DEFINE_string('initialize_from', None, 'Copy BC parameters and input scaling; start a fresh optimizer.')
flags.DEFINE_integer('train_steps', 20000, 'Target total optimizer updates, including restored updates.')
flags.DEFINE_integer('batch_size', 0, 'Override experiment batch size; zero uses config.')
flags.DEFINE_integer('validation_period', 100, 'Validate every N optimizer updates.')
flags.DEFINE_integer('checkpoint_period', 1000, 'Periodic snapshot interval; final always saved.')
flags.DEFINE_integer('eval_n_trajs', 0, 'Use scripts/evaluate_sim.py for explicit independent seeds.')
flags.DEFINE_bool('save_video', False, 'Use scripts/evaluate_sim.py for rollout video.')
flags.DEFINE_bool('debug', False, 'Disable remote logging.')
flags.DEFINE_bool('normalize_proprioception', False, 'Fit periodic FR3 state scaling on training observations only.')
flags.DEFINE_enum('bc_loss', 'nll', ['nll', 'mse'], 'Supervised action objective.')
flags.DEFINE_float('dropout_rate', .25, 'BC network dropout probability.')
flags.DEFINE_float('learning_rate', 3e-4, 'BC Adam initial learning rate.')
flags.DEFINE_integer('decay_steps', 0, 'Optional cosine decay to 1% of initial learning rate.')


def main(_):
    if FLAGS.resume_from and FLAGS.initialize_from:
        raise ValueError('Choose exact resume or parameter initialization, not both')
    if FLAGS.eval_n_trajs or FLAGS.save_video:
        raise ValueError('Use scripts/evaluate_sim.py with an explicit checkpoint and seed manifest')
    if not all((FLAGS.exp_name, FLAGS.demo_path, FLAGS.validation_path, FLAGS.bc_checkpoint_path)):
        raise ValueError('exp_name, demo_path, validation_path and bc_checkpoint_path are required')
    if min(FLAGS.train_steps, FLAGS.validation_period, FLAGS.checkpoint_period) < 1:
        raise ValueError('Training counts and intervals must be positive')
    if not 0 <= FLAGS.dropout_rate < 1 or FLAGS.learning_rate <= 0 or FLAGS.decay_steps < 0:
        raise ValueError('Invalid BC dropout/optimizer configuration')
    config = CONFIG_MAPPING[FLAGS.exp_name]()
    encoder_type = getattr(config, 'bc_encoder_type', config.encoder_type)
    batch_size = FLAGS.batch_size or config.batch_size
    if batch_size < 1:
        raise ValueError('batch_size must be positive')
    root = Path(FLAGS.bc_checkpoint_path)
    root.mkdir(parents=True, exist_ok=False)
    if FLAGS.run_identity_path:
        identity = json.loads(Path(FLAGS.run_identity_path).read_text())
        if not isinstance(identity, dict):
            raise ValueError('Run identity must be a JSON object')
        write_json(root / 'hil_contract.json', identity)
    env = config.get_environment(fake_env=True, save_video=False, classifier=False)
    train, train_source = load_demonstrations(FLAGS.demo_path, 'train')
    validation, val_source = load_demonstrations(FLAGS.validation_path, 'validation')
    check_disjoint(train_source, val_source)
    from serl_launcher.utils.proprioception import fit_proprioception
    proprioception = (fit_proprioception(np.stack([t['observations']['state'] for t in train]))
                      if FLAGS.normalize_proprioception else None)
    resume_config = None
    if FLAGS.resume_from:
        resume_config = json.loads((Path(FLAGS.resume_from) / 'metadata.json').read_text())['config']
        if 'initialization' in resume_config:
            # Exact continuation retains the inherited scaler and initialization lineage.
            proprioception = resume_config.get('proprioception')
    parent = None
    if FLAGS.initialize_from:
        parent_path = Path(FLAGS.initialize_from).resolve()
        parent = json.loads((parent_path / 'metadata.json').read_text())
        parent_config = parent['config']
        expected = dict(kind='bc', exp_name=FLAGS.exp_name, encoder_type=encoder_type,
                        image_keys=list(config.image_keys), bc_loss=FLAGS.bc_loss,
                        dropout_rate=FLAGS.dropout_rate,
                        image_augmentation=getattr(config, 'bc_image_augmentation', True))
        if any(parent_config.get(k) != v for k, v in expected.items()):
            raise ValueError('Initialization model/input contract differs')
        if any(parent_config['train'].get(k) != train_source.get(k)
               for k in ('task_version', 'schema')):
            raise ValueError('Initialization task/schema differs')
        proprioception = parent_config.get('proprioception')
    run_config = {'kind': 'bc', 'exp_name': FLAGS.exp_name, 'seed': FLAGS.seed,
                  'batch_size': batch_size, 'encoder_type': encoder_type,
                  'image_keys': list(config.image_keys), 'train': train_source, 'validation': val_source,
                  'algorithm': 'original make_bc_agent/BCAgent.update; augmentation/dropout unchanged'}
    if proprioception is not None:
        run_config['proprioception'] = proprioception
    if FLAGS.bc_loss != 'nll' or FLAGS.dropout_rate != .25:
        run_config.update(bc_loss=FLAGS.bc_loss, dropout_rate=FLAGS.dropout_rate,
                          algorithm='make_bc_agent with explicit action loss/dropout; image crop unchanged')
    if FLAGS.learning_rate != 3e-4 or FLAGS.decay_steps:
        run_config.update(learning_rate=FLAGS.learning_rate, decay_steps=FLAGS.decay_steps)
    image_augmentation = getattr(config, 'bc_image_augmentation', True)
    if not image_augmentation:
        run_config.update(image_augmentation=False,
                          algorithm='make_bc_agent; fixed calibrated pixels without crop augmentation')
    if parent is not None:
        run_config['initialization'] = dict(
            checkpoint=str(parent_path), state_sha256=sha256(parent_path / 'state.msgpack'),
            metadata_sha256=sha256(parent_path / 'metadata.json'), parent_step=parent['step'],
            parameters_only=True, optimizer_reset=True, input_scaling='inherited unchanged')
    elif resume_config is not None and 'initialization' in resume_config:
        run_config['initialization'] = resume_config['initialization']
    write_json(root / 'config.json', run_config)
    capacity = len(train) + sum(bool(t['dones']) for t in train) + 2
    buffer = MemoryEfficientReplayBuffer(env.observation_space, env.action_space, capacity,
                                        pixel_keys=tuple(config.image_keys))
    buffer.seed(FLAGS.seed)
    for transition in train:
        buffer.insert(transition)
    sample_obs = train[0]['observations']
    agent = make_bc_agent(FLAGS.seed, sample_obs, train[0]['actions'],
                          image_keys=config.image_keys, encoder_type=encoder_type,
                          proprioception=proprioception, loss=FLAGS.bc_loss, dropout_rate=FLAGS.dropout_rate,
                          learning_rate=FLAGS.learning_rate, decay_steps=FLAGS.decay_steps,
                          image_augmentation=image_augmentation)
    del train
    if FLAGS.initialize_from:
        state, _ = initialize_parameters(FLAGS.initialize_from, agent.state)
        agent = agent.replace(state=state)
    if FLAGS.resume_from:
        state, restored_meta = restore_snapshot(FLAGS.resume_from, agent.state)
        if restored_meta['config'] != run_config:
            raise ValueError('Resume config/data provenance differs from original run')
        agent = agent.replace(state=state)
        buffer.np_random.bit_generator.state = restored_meta['data_rng']
    first_step = int(agent.state.step)
    if first_step >= FLAGS.train_steps:
        raise ValueError('train_steps must exceed restored optimizer step')
    logger = make_wandb_logger(project='hil-serl', description=FLAGS.exp_name, debug=FLAGS.debug)
    metrics = []
    initial = bc_validation(agent, validation, batch_size)
    initial.update(step=first_step)
    metrics.append(initial)
    best_mse = float('inf')
    best_checkpoint = None
    started = time.monotonic()
    print(f'BC CUDA devices: {[d.device_kind for d in jax.devices()]}; start={first_step}', flush=True)
    with open(root / 'metrics.jsonl', 'w') as stream:
        stream.write(json.dumps(initial) + '\n'); stream.flush()
        for _ in range(first_step, FLAGS.train_steps):
            batch = buffer.sample(batch_size)
            agent, update_info = agent.update(batch)
            step = int(agent.state.step)
            if not np.isfinite(float(update_info['actor_loss'])):
                raise FloatingPointError(f'Nonfinite BC loss at update {step}')
            validate = step % FLAGS.validation_period == 0 or step == FLAGS.train_steps
            improved = False
            if validate:
                entry = bc_validation(agent, validation, batch_size)
                entry.update(step=step, actor_loss=float(update_info['actor_loss']),
                             training_mse_sum_axes=float(update_info['mse']),
                             seconds=time.monotonic() - started)
                improved = entry['normalized_action_mse'] < best_mse
                best_mse = min(best_mse, entry['normalized_action_mse'])
                metrics.append(entry)
                stream.write(json.dumps(entry) + '\n'); stream.flush()
                if logger:
                    logger.log({'bc': entry}, step=step)
                print(f'BC update {step}: validation MSE={entry["normalized_action_mse"]:.6f}', flush=True)
            if improved or step % FLAGS.checkpoint_period == 0 or step == FLAGS.train_steps:
                snapshot = save_snapshot(root / 'checkpoints', agent.state,
                                         {'config': run_config, 'data_rng': buffer.np_random.bit_generator.state})
                if improved:
                    best_checkpoint = str(snapshot.resolve())
    # Exact restoration of the final state and deterministic next-update equivalence.
    final = snapshot
    restored, _ = restore_snapshot(final, agent.state)
    if not tree_equal(agent.state, restored):
        raise AssertionError('Checkpoint did not restore the complete optimizer/model/RNG state')
    restored_agent = agent.replace(state=restored)
    expected = np.asarray(agent.sample_actions(sample_obs, argmax=True))
    actual = np.asarray(restored_agent.sample_actions(sample_obs, argmax=True))
    np.testing.assert_array_equal(expected, actual)
    probe = buffer.sample(batch_size)
    next_a, _ = agent.update(probe)
    next_b, _ = restored_agent.update(probe)
    jax.block_until_ready(next_b)
    delta = parameter_delta(agent.state.params, next_b.state.params)
    if delta <= 0 or not tree_equal(next_a.state, next_b.state):
        raise AssertionError('Restored next update is not equivalent or parameters did not change')
    write_json(root / 'report.json', {
        'status': 'passed', 'devices': [d.device_kind for d in jax.devices()],
        'start_update': first_step, 'final_update': int(agent.state.step),
        'updates_this_run': int(agent.state.step) - first_step,
        'seconds': time.monotonic() - started, 'initial_validation': initial,
        'final_validation': metrics[-1], 'best_validation_mse': best_mse,
        'best_checkpoint': best_checkpoint, 'final_checkpoint': str(final.resolve()),
        'checkpoint_complete_tree_equal': True, 'restored_action_exact': True,
        'restored_next_update_exact': True, 'next_update_parameter_max_delta': delta,
        'verification_clone_updates': 2, 'training_data': train_source, 'validation_data': val_source,
    })
    env.close()
    print(f'BC complete: {root}', flush=True)


if __name__ == '__main__':
    app.run(main)
