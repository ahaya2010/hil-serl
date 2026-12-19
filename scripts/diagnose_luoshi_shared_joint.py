#!/usr/bin/env python3
"""Joint offline SAC after shared-encoder critic pretraining; no hardware IO.

Restore the entire critic checkpoint. Its actor heads still come from NLL BC,
but its shared visual encoder must not be overwritten with the older BC encoder.
One learner step is two critic updates and one actor/temperature update.
"""
import argparse
from collections import Counter
from collections.abc import Mapping
import json
import os
from pathlib import Path
import time

os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')

import jax
import numpy as np

from diagnose_luoshi_critic_pretraining import terminal_metrics
from luoshi_env.critic_failure_data import load_diagnostic_snapshot
from luoshi_env.episodes import digest, file_hash
from luoshi_env.framewise_evaluation import evaluate_frames, save_framewise
from luoshi_env.learning import batch
from luoshi_env.policies import create_agent
from luoshi_env.policy_likelihood import evaluate_likelihood
from luoshi_env.sac_data import BalancedReplaySampler
from luoshi_env.training_defaults import BATCH_SIZE, CTA_RATIO, learner_update
from serl_launcher.utils.offline_training import (
    json_value, parameter_delta, restore_snapshot, save_snapshot,
)
from usb_insertion.recording import atomic_json


def equal_tree(first, second):
    """Equality includes structure, unlike a leaf-only zip comparison."""
    return (jax.tree_util.tree_structure(first) == jax.tree_util.tree_structure(second)
            and all(np.array_equal(np.asarray(a), np.asarray(b)) for a, b in zip(
                jax.tree_util.tree_leaves(first), jax.tree_util.tree_leaves(second))))


def actor_heads(params):
    return {key: value for key, value in params['modules_actor'].items() if key != 'encoder'}


def optimizer_counts(state):
    """Inspect all Optax schedule/Adam counters without copying moment tensors."""
    counts = {}

    def visit(value, path):
        if hasattr(value, '_asdict'):
            value = value._asdict()
        if isinstance(value, Mapping):
            for key, child in value.items():
                if key == 'count':
                    array = np.asarray(child)
                    if array.shape != () or not np.issubdtype(array.dtype, np.integer):
                        raise ValueError('Unexpected optimizer counter: ' + path)
                    counts[path + '/count'] = int(array)
                elif key not in ('mu', 'nu', 'trace'):
                    visit(child, path + '/' + str(key))
        elif isinstance(value, (list, tuple)):
            for index, child in enumerate(value):
                visit(child, path + '/' + str(index))

    for name, value in state.opt_states.items():
        visit(value, name)
        if not any(key.startswith(name + '/') for key in counts):
            raise ValueError('Missing optimizer counters: ' + name)
    return counts


def require_counts(state, baseline, learner_steps):
    current = optimizer_counts(state)
    if current.keys() != baseline.keys():
        raise AssertionError('Optimizer counter structure changed')
    for path, start in baseline.items():
        multiplier = CTA_RATIO if path.startswith('critic/') else 1
        if current[path] != start + multiplier * learner_steps:
            raise AssertionError(f'Wrong update count for {path}: {current[path]}')
    return current


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True,
                        help='Original fixed expert/failure diagnostic snapshot')
    parser.add_argument('--buffers', type=Path, required=True)
    parser.add_argument('--critic-checkpoint', type=Path, required=True)
    parser.add_argument('--bc-checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--learner-steps', type=int, default=10000)
    args = parser.parse_args()
    if args.learner_steps < 1:
        parser.error('--learner-steps must be positive')
    if BATCH_SIZE != 256 or CTA_RATIO != 2:
        raise ValueError('This experiment requires batch256 and CTA2')
    source, buffers = args.source.resolve(), args.buffers.resolve()
    cp, bc_cp = args.critic_checkpoint.resolve(), args.bc_checkpoint.resolve()
    out = args.output.resolve()
    if out.exists():
        raise FileExistsError(out)
    meta = json.loads((cp/'metadata.json').read_text())
    bc_meta = json.loads((bc_cp/'metadata.json').read_text())
    spec = meta['model']
    parent_config = meta['training_config']
    parent_report = json.loads((cp.parent.parent/'report.json').read_text())
    if (parent_report.get('status') != 'completed'
            or spec.get('architecture') != 'shared-sac-v2'
            or spec['inputs'].get('visual_history') != 1
            or not parent_config.get('actor_head_frozen')
            or not parent_config.get('temperature_frozen')
            or not parent_config.get('shared_encoder_updated_by_critic')):
        raise ValueError('Require completed shared-encoder, current-frame critic pretraining')
    if (meta['contract'] != bc_meta['contract']
            or spec['inputs'] != bc_meta['model']['inputs']
            or bc_meta['model'].get('loss') != 'nll'
            or bc_meta['model'].get('hidden_dims') != [512, 512, 512]
            or Path(meta['parent']).resolve() != bc_cp
            or Path(parent_config['source']).resolve() != source):
        raise ValueError('BC parent, observation contract or source snapshot differs')
    expected = dict(actor_hidden_dims=[512, 512, 512], actor_lr=3e-4,
                    critic_lr=3e-4, temperature_lr=3e-4, temperature_init=.01,
                    initial_std=None, std_max=5., discount=.98, tau=.005,
                    target_entropy=-3, bc_actor_weight=0.)
    if any(spec['sac'].get(key) != value for key, value in expected.items()):
        raise ValueError('Parent differs from this experiment\'s USB-task SAC configuration')
    split, groups, terminals, _, _, _ = load_diagnostic_snapshot(source, buffers, meta['contract'])
    if (split != meta['data_split'] or parent_config['dataset_counts'] != {
            key: len(value) for key, value in groups.items()}):
        raise ValueError('Frozen dataset changed since critic pretraining')
    protected = bc_meta['training_data']['frozen_split']
    held_ids = set(split['groups']['demo_validation'] + split['groups']['failure_validation'])
    if set(protected['training_episode_ids']) & held_ids:
        raise ValueError('BC has seen this experiment\'s validation episodes')
    train_ids = set(split['groups']['demo_train'] + split['groups']['failure_train'])
    if train_ids & set(protected['validation_episode_ids'] + protected['test_episode_ids']):
        raise ValueError('Training data overlaps protected BC holdouts')

    provenance = {str(path): file_hash(path) for path in (
        source/'split.json', source/'data-audit.json', source/'candidate-samples.json',
        cp/'metadata.json', cp/'state.msgpack', bc_cp/'metadata.json', bc_cp/'state.msgpack')}
    replay_hashes = {}
    for eid, sha in split['commit_sha256'].items():
        marker = buffers/'commits'/(eid+'.json')
        if file_hash(marker) != sha:
            raise ValueError('Source commit changed: ' + eid)
        provenance[str(marker)] = sha
        entry = json.loads(marker.read_text())['buffers']['buffer']
        replay_hashes[str(buffers/entry['file'])] = entry['sha256']

    model = create_agent(meta['contract'], spec)
    restored, _ = restore_snapshot(cp, model.state)
    model = model.replace(state=restored)
    bc = create_agent(bc_meta['contract'], bc_meta['model'])
    bc_state, _ = restore_snapshot(bc_cp, bc.state)
    if not equal_tree(actor_heads(model.state.params), actor_heads(bc_state.params)):
        raise AssertionError('Critic checkpoint actor heads differ from the specified BC')
    del bc, bc_state
    if 'encoder' in model.state.params['modules_critic']:
        raise AssertionError('Expected one shared encoder, not independent encoders')
    if model.agent.config['backup_entropy'] or not model.agent.config['strict_optimizer_selection']:
        raise ValueError('Unexpected entropy backup or inactive-optimizer semantics')
    initial = model.state
    initial_step = int(initial.step)
    initial_counts = optimizer_counts(initial)
    for path, count in initial_counts.items():
        if count != (initial_step if path.startswith('critic/') else 0):
            raise AssertionError('Parent optimizer counters are not critic-only: ' + path)
    if not equal_tree(restored, model.state):
        raise AssertionError('Restoration changed parameters, targets or optimizer state')
    rows = groups['demo_validation']
    sampler = BalancedReplaySampler(dict(human=groups['demo_train'], online=groups['failure_train']),
                                    BATCH_SIZE, 0.)
    rng = np.random.default_rng()
    rng.bit_generator.state = meta['data_rng']
    milestones = sorted({0, args.learner_steps, *(step for step in (
        250, 500, 1000, 2000, 5000, 10000, 30000) if step <= args.learner_steps)})
    config = dict(model=spec, batch_size=BATCH_SIZE, cta_ratio=CTA_RATIO,
        learner_steps=args.learner_steps, initial_critic_updates=initial_step,
        planned_additional_critic_updates=CTA_RATIO*args.learner_steps,
        planned_actor_updates=args.learner_steps, planned_temperature_updates=args.learner_steps,
        source=str(source), buffers=str(buffers), critic_checkpoint=str(cp), bc_checkpoint=str(bc_cp),
        initialization='Complete critic checkpoint, including targets and optimizer; BC heads verified',
        policy_note='Shared encoder differs from original BC; actor-head weights are BC weights',
        sampling=sampler.description(), terminal_fraction=0., warmup=0, online_utd=0.,
        backup_entropy=False, reward=parent_config['reward'], milestones=milestones,
        dataset_counts={key:len(value) for key,value in groups.items()},
        dataset_episodes={key:len(value) for key,value in split['groups'].items()},
        parameter_defaults='Original USB task SAC hyperparameters; previously requested 512x3 actor retained',
        variance='Retain NLL-trained actor std head; learned std clipped to [1e-5,5]',
        inputs=provenance, replay_files=replay_hashes, script_sha256=file_hash(Path(__file__)),
        hardware_used=False, deployable=False)
    out.mkdir(parents=True, exist_ok=False)
    atomic_json(out/'config.json', config)
    atomic_json(out/'split.json', split)
    counts, evaluations = Counter(), []
    began = time.monotonic()
    learner_step = 0

    def update_counts(step):
        return dict(learner_steps=step, critic_pretraining_updates=initial_step,
            additional_critic_updates=CTA_RATIO*step, total_critic_updates=initial_step+CTA_RATIO*step,
            actor_updates=step, temperature_updates=step)

    def inspect(step):
        counters = require_counts(model.state, initial_counts, step)
        if int(model.state.step) != initial_step+CTA_RATIO*step:
            raise AssertionError('State step differs from cumulative critic updates')
        values = evaluate_frames(model, rows, [0, 0, -1, 0, 0, 0])
        values.update(evaluate_likelihood(model, rows))
        result = dict(**update_counts(step), terminal=terminal_metrics(model, terminals),
            alpha=float(model.agent.forward_temperature()),
            actor_nll=float(values['actor_nll'].mean()),
            actor_nll_median=float(np.median(values['actor_nll'])),
            actor_std_mean=float(values['actor_std'].mean()),
            actor_mean_abs_action=float(np.abs(values['actor_actions']).mean()),
            actor_max_abs_action=float(np.abs(values['actor_actions']).max()),
            actor_saturation_fraction=float((np.abs(values['actor_actions'])>.95).mean()),
            optimizer_counts=counters)
        checkpoint = save_snapshot(out/'checkpoints', model.state, dict(
            model=spec, contract=meta['contract'], contract_sha256=digest(meta['contract']),
            task_objective=meta['contract'].get('task_objective'), parent=str(cp),
            bc_parent=str(bc_cp), diagnostic_only=True, experimental_offline=True, deployable=False,
            training_config=config, data_split=split, data_rng=rng.bit_generator.state,
            update_counts=update_counts(step), evaluation=result))
        report = save_framewise(out/'framewise'/checkpoint.name, rows, values, dict(
            checkpoint=str(checkpoint), checkpoint_sha256=file_hash(checkpoint/'state.msgpack'),
            policy='sac', large_action=[0,0,-1,0,0,0], hardware_used=False,
            update_counts=update_counts(step),
            nll_definition='-log pi(recorded action|observation), evaluation mode; sum across six axes'))
        result['my_metrics'] = report['metrics']
        evaluations.append(result)
        atomic_json(out/'evaluation.json', evaluations)
        reloaded, _ = restore_snapshot(checkpoint, model.state)
        if not equal_tree(reloaded, model.state):
            raise AssertionError('Saved checkpoint differs from live experiment state')
        print('EVALUATED', step, 'critic_total', int(model.state.step),
              'actor_mse', report['metrics']['actor_mse']['mean'],
              'online_gap', report['metrics']['online_gap']['mean'],
              'nll', result['actor_nll'], 'alpha', result['alpha'], flush=True)

    def make_batch():
        selected = sampler.sample(rng)
        demo_count = sum(row['infos']['episode_id'] in train_demo_ids for row in selected)
        if demo_count != BATCH_SIZE//2:
            raise AssertionError('Demo/failure sampling ratio changed')
        counts['batches'] += 1
        counts['samples'] += len(selected)
        counts['demo_samples'] += demo_count
        counts['failure_samples'] += len(selected)-demo_count
        counts['terminal_success'] += sum(int(row['dones'] and row['rewards']==1) for row in selected)
        counts['terminal_failure'] += sum(int(row['dones'] and row['rewards']==0) for row in selected)
        counts['batches_without_terminal'] += int(not any(row['dones'] for row in selected))
        return batch(selected)

    train_demo_ids = set(split['groups']['demo_train'])
    try:
        inspect(0)
        with (out/'metrics.jsonl').open('x') as log:
            for learner_step in range(1, args.learner_steps+1):
                model, metrics = learner_update(model, make_batch, cta_ratio=CTA_RATIO)
                if learner_step == 1:
                    require_counts(model.state, initial_counts, 1)
                    deltas = dict(
                        actor_heads=parameter_delta(actor_heads(initial.params), actor_heads(model.state.params)),
                        shared_encoder=parameter_delta(initial.params['modules_actor']['encoder'],
                                                       model.state.params['modules_actor']['encoder']),
                        critic=parameter_delta(initial.params['modules_critic'],model.state.params['modules_critic']),
                        temperature=parameter_delta(initial.params['modules_temperature'],model.state.params['modules_temperature']))
                    if any(value <= 0 for value in deltas.values()):
                        raise AssertionError('First joint learner step did not update all intended parameters')
                    atomic_json(out/'first-update-check.json',dict(status='passed', parameter_deltas=deltas,
                        initial_optimizer_counts=initial_counts, optimizer_counts=optimizer_counts(model.state),
                        **update_counts(1)))
                if learner_step % 50 == 0 or learner_step == 1 or learner_step in milestones:
                    metrics = json_value(jax.device_get(metrics))
                    if not all(np.isfinite(np.asarray(value)).all() for value in jax.tree_util.tree_leaves(metrics)):
                        raise FloatingPointError('Nonfinite training metrics')
                    log.write(json.dumps(dict(**update_counts(learner_step),
                        seconds=time.monotonic()-began, metrics=metrics), allow_nan=False)+'\n')
                    log.flush()
                    atomic_json(out/'progress.json',dict(status='training', step=learner_step,
                        target=args.learner_steps, seconds=time.monotonic()-began, **update_counts(learner_step)))
                if learner_step in milestones:
                    inspect(learner_step)
        for path, sha in {**provenance, **replay_hashes}.items():
            if file_hash(Path(path)) != sha:
                raise ValueError('Source artifact changed during training: ' + path)
        if counts['batches'] != CTA_RATIO*args.learner_steps:
            raise AssertionError('Wrong number of fresh minibatches')
        atomic_json(out/'report.json',dict(status='completed',config=config,
            evaluation=evaluations,sampling_counts=dict(counts),seconds=time.monotonic()-began,
            **update_counts(args.learner_steps),hardware_used=False,deployable=False,
            limitations='Offline, fixed snapshot and one seed. Candidate Q ordering is not measured task return.'))
        atomic_json(out/'progress.json',dict(status='completed',step=args.learner_steps,
            target=args.learner_steps, **update_counts(args.learner_steps)))
    except BaseException as exc:
        atomic_json(out/'progress.json',dict(status='failed',step=learner_step,
            target=args.learner_steps,error=f'{type(exc).__name__}: {exc}',seconds=time.monotonic()-began))
        raise
    print('COMPLETE', out, flush=True)


if __name__ == '__main__':
    main()
