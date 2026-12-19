#!/usr/bin/env python3
"""Continue a frozen-actor critic diagnostic with joint SAC updates, offline."""
import argparse
import copy
from collections import Counter
import json
import os
from pathlib import Path
import time

os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')

import jax
import numpy as np
from PIL import Image

from diagnose_luoshi_critic_failures import ranking
from diagnose_luoshi_critic_pretraining import terminal_metrics
from luoshi_env.bc_evaluation import evaluate
from luoshi_env.critic_failure_data import load_diagnostic_snapshot
from luoshi_env.episodes import digest, file_hash
from luoshi_env.learning import batch
from luoshi_env.model_inputs import transform_observation
from luoshi_env.policies import create_agent
from luoshi_env.sac_data import BalancedReplaySampler
from luoshi_env.training_defaults import LEARNING_RATE, DISCOUNT, learner_update
from serl_launcher.utils.offline_training import (
    json_value, parameter_delta, restore_snapshot, save_snapshot, tree_equal, write_json,
)


@jax.jit
def policy_probe(core, observations):
    dist = core.forward_policy(observations, train=False)
    return dist.mode(), dist.distribution.stddev()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--buffers', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--updates', type=int, default=30000)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--cta-ratio', type=int, default=1)
    parser.add_argument('--optimization-defaults', choices=('checkpoint', 'current'),
                        default='checkpoint', help='Current resets optimizers/alpha, retaining compatible network weights')
    parser.add_argument('--additional-data', type=Path,
                        help='Audited full-data extension; evaluation episodes remain fixed')
    parser.add_argument('--bc-actor-weight', type=float, default=0.)
    parser.add_argument('--bc-reference-metadata', type=Path)
    parser.add_argument('--bc-reference-manifest', type=Path)
    args = parser.parse_args()
    if args.updates < 1:
        parser.error('--updates must be positive')
    if args.batch_size < 2 or args.batch_size % 2:
        parser.error('--batch-size must be positive and even for 50:50 sampling')
    if args.cta_ratio < 1:
        parser.error('--cta-ratio must be positive')
    if not np.isfinite(args.bc_actor_weight) or args.bc_actor_weight < 0:
        parser.error('BC weight must be finite and nonnegative')
    if bool(args.bc_reference_metadata) != bool(args.bc_reference_manifest):
        parser.error('Provide both BC reference metadata and manifest')
    if args.bc_reference_metadata and not args.bc_actor_weight:
        parser.error('BC references require a positive BC weight')
    source, cp, out = args.source.resolve(), args.checkpoint.resolve(), args.output.resolve()
    meta = json.loads((cp / 'metadata.json').read_text())
    prior = json.loads((source / 'report.json').read_text())
    if (prior['status'] != 'completed' or not meta['training_config']['actor_frozen']
            or meta['model']['inputs']['visual_history'] != 1):
        raise ValueError('Require completed, current-frame frozen-actor diagnostic')
    model_config = copy.deepcopy(meta['model'])
    if args.optimization_defaults == 'current':
        model_config['sac'].update(actor_lr=LEARNING_RATE, critic_lr=LEARNING_RATE,
            temperature_lr=LEARNING_RATE, discount=DISCOUNT, temperature_init=.01,
            tau=.005, target_entropy=-meta['contract']['action_shape'][0]/2,
            std_max=5., train_resnet=False, bc_actor_weight=0.,
            strict_optimizer_selection=True)
        for key in ('fixed_std', 'fixed_temperature', 'deterministic_ablation'):
            model_config['sac'].pop(key, None)
    if args.cta_ratio > 1:
        # A critic-only update must not advance Actor Adam or apply its momentum.
        model_config['sac']['strict_optimizer_selection'] = True
    if args.bc_actor_weight:
        model_config['sac'].update(bc_actor_weight=args.bc_actor_weight,
            bc_source='demo+reviewed-intervention' if args.bc_reference_metadata else 'demo')
    model = create_agent(meta['contract'], model_config)
    fresh = model.state
    restored, _ = restore_snapshot(cp, model.state)
    parent_state = restored
    if args.optimization_defaults == 'current':
        from flax.core import FrozenDict, freeze, unfreeze
        params, targets = unfreeze(restored.params), unfreeze(restored.target_params)
        for tree in (params, targets):
            tree['modules_temperature'] = unfreeze(fresh.params['modules_temperature'])
        if isinstance(restored.params, FrozenDict):
            params, targets = freeze(params), freeze(targets)
        restored = restored.replace(params=jax.device_put(params),
            target_params=jax.device_put(targets), opt_states=fresh.opt_states)
    model = model.replace(state=restored)  # Regular SACAgent, not FrozenActorSAC.
    for field in ('params', 'target_params'):
        for name in ('modules_actor', 'modules_critic'):
            if not tree_equal(getattr(parent_state, field)[name], getattr(model.state, field)[name]):
                raise AssertionError(f'Initialization changed {field}/{name}')
    initial = model.state
    initial_step = int(initial.step)
    source_sha = file_hash(cp / 'state.msgpack')
    source_hashes = {name: file_hash(source / name) for name in (
        'split.json', 'data-audit.json', 'candidate-samples.json', 'candidate-actions.npz')}
    split, groups, terminals, selected, info, validation = load_diagnostic_snapshot(
        source, args.buffers, meta['contract'])
    if split != meta['data_split']:
        raise ValueError('Checkpoint dataset partition differs from source')
    if prior['config']['dataset_counts'] != {k: len(v) for k, v in groups.items()}:
        raise ValueError('Checkpoint dataset counts differ')
    extension = None
    if args.additional_data:
        from luoshi_env.full_sac_snapshot import extend_training_snapshot
        split, extension = extend_training_snapshot(args.additional_data, args.buffers,
            meta['contract'], split, groups, terminals)
    references, reference_audit = [], None
    if args.bc_reference_metadata:
        from luoshi_env.bc_reference_data import load_reviewed_interventions
        protected = [eid for group, ids in split['groups'].items()
                     if group.endswith(('validation', 'test')) for eid in ids]
        references, reference_audit = load_reviewed_interventions(
            args.bc_reference_metadata, args.bc_reference_manifest, args.buffers,
            meta['contract'], protected)
    demo_ids = set(split['groups']['demo_train'])
    bc_rng = np.random.default_rng(43)  # Separate RNG: RL sample sequence remains identical.
    obs = {k: np.stack([r['observations'][k] for r in selected])
           for k in ('state', *model.image_keys)}
    names = ['recorded', 'bc5500', 'zero', 'bc_x2', 'bc_x4', 'bc_reversed']
    names += [f'axis{axis}_{sign:+d}_{amplitude}' for amplitude in (.5, 1.)
              for axis in range(meta['contract']['action_shape'][0]) for sign in (-1, 1)]
    fixed = np.load(source / 'candidate-actions.npz')['actions']
    np.testing.assert_array_equal(fixed[0], np.stack([r['actions'] for r in selected]))
    single = json.loads((source / 'single-observation-q/report.json').read_text())['sample']
    single_id = info.index(single)
    pure = np.zeros_like(fixed[1]); pure[:, 2] = -1
    fixed = np.concatenate([fixed, pure[None]])
    names += ['pure_z_minus_one', 'current_actor']
    sampler = BalancedReplaySampler(dict(human=groups['demo_train'],
        online=groups['failure_train'] + groups.get('online_success_train', [])), args.batch_size, 0.)
    rng = np.random.default_rng()
    rng.bit_generator.state = meta['data_rng']  # Continue sampling, do not replay first 20k.
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / 'split.json', split)
    if reference_audit:
        write_json(out / 'bc-reference-audit.json', reference_audit)
    write_json(out / 'candidate-samples.json', info)
    np.savez_compressed(out / 'fixed-candidate-actions.npz', actions=fixed)
    Image.fromarray(obs['wrist_left'][single_id, 0]).save(out / 'single-input.png')
    milestones = sorted({0, args.updates, *(v for v in (
        1, 100, 500, 1000, 2000, 5000, 10000, 20000, 30000) if v <= args.updates),
        *range(40000, args.updates + 1, 10000)})
    config = dict(parent_checkpoint=str(cp), parent_sha256=source_sha,
                  source=str(source), source_hashes=source_hashes,
                  additional_data=extension,
                  critic_pretraining_updates=initial_step, joint_updates=args.updates,
                  model=model_config, batch_size=args.batch_size, terminal_fraction=0.,
                  cta_ratio=args.cta_ratio, learner_steps=args.updates,
                  optimization_defaults=args.optimization_defaults,
                  optimizer_initialization='fresh' if args.optimization_defaults == 'current' else 'parent',
                  architecture_exception='retain BC5500-compatible network and separate encoders',
                  step_definition=f'{args.cta_ratio} critic updates; one actor and temperature update per learner step',
                  bc_regularization=dict(weight=args.bc_actor_weight, reference=reference_audit,
                      batches=f'{args.batch_size // 2} original RL demo samples + '
                              f'{args.batch_size // 2} reviewed interventions' if references
                              else 'mask original RL demo samples',
                      constrains='deterministic tanh(mean) only; SAC entropy/std remain trainable'),
                  sampling=sampler.description(), milestones=milestones,
                  dataset_counts={k: len(v) for k, v in groups.items()},
                  backup_entropy=bool(model.config['backup_entropy']),
                  networks_to_update=['actor', 'critic', 'temperature'], warmup=0,
                  reward=prior['config']['reward'], fixed_candidates=names[:-1],
                  single_sample=single, single_sample_index=single_id,
                  hardware_used=False, deployable=False,
                  script_sha256=file_hash(Path(__file__)))
    write_json(out / 'config.json', config)
    evaluations, counts = [], Counter()
    began = time.monotonic()

    def inspect(step):
        means, stds = [], []
        for start in range(0, len(selected), 32):
            ids = np.minimum(np.arange(start, start + 32), len(selected) - 1)
            count = min(32, len(selected) - start)
            o = transform_observation({k: v[ids] for k, v in obs.items()},
                                      model.inputs, model.image_keys)
            a, sd = policy_probe(model.agent, o)
            means.extend(np.asarray(a)[:count]); stds.extend(np.asarray(sd)[:count])
        means, stds = np.asarray(means), np.asarray(stds)
        actions = np.concatenate([fixed, means[None]])
        ranks, q, grad = ranking(model, obs, actions, names, info)
        if step == 0:
            # Exact checkpoint weights are verified above; historic GPU/JIT
            # outputs are a numerical comparison, not a weight identity check.
            old_q = np.load(source / f'scores-{initial_step}.npz')['q']
            write_json(out/'initialization-audit.json', dict(
                actor_critic_and_target_weights_exactly_equal_parent=True,
                historical_actor_max_abs_difference=float(abs(means-fixed[1]).max()),
                historical_q_max_abs_difference=float(abs(q[:len(old_q)]-old_q).max()),
                historical_output_atol=5e-4))
            np.testing.assert_allclose(means, fixed[1], atol=5e-4)
            np.testing.assert_allclose(q[:len(old_q)], old_q, atol=5e-4)
            if not all(tree_equal(restored.opt_states[k], model.state.opt_states[k])
                       for k in ('actor', 'critic', 'temperature')):
                raise AssertionError('Restoration changed optimizer state')
        dynamics = {}
        for group in ('demo_validation', 'failure_validation'):
            mask = np.array([v['group'] == group and not v['terminal'] for v in info])
            dynamics[group] = dict(mean_abs_action=float(abs(means[mask]).mean()),
                per_axis_mean_abs=np.mean(abs(means[mask]), axis=0).tolist(),
                max_abs_action=float(abs(means[mask]).max()),
                saturation_fraction=float((abs(means[mask]) > .95).mean()),
                gaussian_std_mean=float(stds[mask].mean()),
                gaussian_std_per_axis=stds[mask].mean(axis=0).tolist(),
                mse_vs_bc=float(np.mean((means[mask]-fixed[1, mask])**2)))
        result = dict(step=step, learner_step=step, cumulative_updates=int(model.state.step),
            update_counts=dict(learner_steps=step, critic=step*args.cta_ratio,
                               actor=step, temperature=step),
            terminal=terminal_metrics(model, terminals), ranking=ranks,
            validation=evaluate(model, validation, 16), action_dynamics=dynamics,
            alpha=float(model.agent.forward_temperature()), single_observation={
                name: dict(action=actions[i, single_id].tolist(),
                           q1=float(q[i, 0, single_id]), q2=float(q[i, 1, single_id]),
                           q_mean=float(q[i, :, single_id].mean()))
                for i, name in enumerate(names)})
        evaluations.append(result)
        np.savez_compressed(out / f'scores-{step}.npz', q=q, gradient=grad,
                            current_actions=means, gaussian_stds=stds)
        write_json(out / 'evaluation.json', evaluations)
        checkpoint = save_snapshot(out / 'checkpoints', model.state, dict(model=model_config,
            contract=meta['contract'], contract_sha256=digest(meta['contract']),
            task_objective=meta['contract']['task_objective'], parent=str(cp),
            diagnostic_only=True, experimental_offline=True, deployable=False,
            training_config=config, data_split=split, data_rng=rng.bit_generator.state,
            bc_data_rng=bc_rng.bit_generator.state,
            joint_updates=step, learner_steps=step, validation=result['validation'],
            update_schedule=dict(cta_ratio=args.cta_ratio), evaluation=result))
        from luoshi_env.framewise_evaluation import record_checkpoint_metrics
        record_checkpoint_metrics(model, groups['demo_validation'], checkpoint,
                                  out/'framewise'/checkpoint.name)
        print('EVALUATED', step, 'mse', result['validation']['normalized_action_mse'],
              'single large Q', result['single_observation']['pure_z_minus_one']['q_mean'],
              'alpha', result['alpha'], flush=True)

    def make_training_batch():
        rows = sampler.sample(rng)
        counts['samples'] += len(rows)
        counts['terminal_success'] += sum(bool(r['dones']) and r['rewards'] == 1 for r in rows)
        counts['terminal_failure'] += sum(bool(r['dones']) and r['rewards'] == 0 for r in rows)
        counts['batches_without_terminal'] += int(not any(r['dones'] for r in rows))
        training_batch = batch(rows)
        if args.bc_actor_weight:
            if references:
                bc_rows = [r for r in rows if r['infos']['episode_id'] in demo_ids]
                if len(bc_rows) != args.batch_size // 2:
                    raise AssertionError('RL demo half changed')
                bc_rows += [references[i] for i in bc_rng.integers(
                    len(references), size=args.batch_size // 2)]
                reference_batch = batch(bc_rows)
                training_batch = training_batch.copy(add_or_replace={
                    'bc_observations': reference_batch['observations'],
                    'bc_actions': reference_batch['actions'],
                    'bc_mask': np.ones(args.batch_size, np.float32)})
            else:
                training_batch = training_batch.copy(add_or_replace={'bc_mask': np.asarray([
                    r['infos']['episode_id'] in demo_ids for r in rows], np.float32)})
        return training_batch

    inspect(0)
    with (out / 'metrics.jsonl').open('x') as stream:
        for step in range(1, args.updates + 1):
            model, metrics = learner_update(model, make_training_batch, cta_ratio=args.cta_ratio)
            jax.block_until_ready(metrics)
            if step % 50 == 0 or step in milestones:
                values = json_value(metrics)
                if not all(np.isfinite(np.asarray(v)).all()
                           for v in jax.tree_util.tree_leaves(values)):
                    raise FloatingPointError('Nonfinite update metrics')
                stream.write(json.dumps(dict(step=step, learner_step=step,
                    cumulative_updates=int(model.state.step),
                    seconds=time.monotonic()-began, metrics=values))+'\n')
                stream.flush()
                write_json(out / 'progress.json', dict(status='training', step=step,
                           learner_step=step, critic_updates=step*args.cta_ratio,
                           target=args.updates, seconds=time.monotonic()-began))
            if step in milestones:
                inspect(step)
    for eid, sha in split['commit_sha256'].items():
        if file_hash(args.buffers / 'commits' / (eid + '.json')) != sha:
            raise ValueError('Source commit changed: ' + eid)
    if file_hash(cp / 'state.msgpack') != source_sha:
        raise ValueError('Parent checkpoint changed')
    if reference_audit:
        for entry in reference_audit['episodes']:
            if file_hash(args.buffers / 'commits' / (entry['episode']+'.json')) != entry['commit_sha256']:
                raise ValueError('BC reference changed')
    if any(file_hash(source / name) != sha for name, sha in source_hashes.items()):
        raise ValueError('Parent data snapshot changed')
    if extension and file_hash(args.additional_data) != extension['sha256']:
        raise ValueError('Full-data snapshot changed')
    deltas = {name: parameter_delta(initial.params['modules_'+name],
              model.state.params['modules_'+name]) for name in ('actor', 'critic', 'temperature')}
    if tree_equal(initial.params['modules_actor'], model.state.params['modules_actor']):
        raise AssertionError('Actor did not update')
    write_json(out / 'report.json', dict(status='completed', config=config, evaluation=evaluations,
        sampling_counts=dict(counts), parameter_deltas=deltas,
        seconds=time.monotonic()-began, hardware_used=False, deployable=False,
        limitations='Offline, one seed; candidate Q is a prediction, not measured action return.'))
    write_json(out / 'progress.json', dict(status='completed', step=args.updates, target=args.updates))
    print('COMPLETE', out, flush=True)


if __name__ == '__main__':
    main()
