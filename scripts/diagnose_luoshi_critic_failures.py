#!/usr/bin/env python3
"""Frozen BC5500 critic diagnostic with uniform 50/50 expert/failure sampling.

No robot connection, actor publication, or modification of source labels/replay.
Human failure rewards require an explicit command-line acknowledgement.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import time

os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')

import jax
import numpy as np

from diagnose_luoshi_critic_pretraining import FrozenActorSAC, action_gradient, score, terminal_metrics
from luoshi_env.bc_evaluation import evaluate
from luoshi_env.critic_failure_data import discover, load_rows, prepare_rows
from luoshi_env.episodes import file_hash
from luoshi_env.learning import batch
from luoshi_env.model_inputs import InputAgent, transform_observation
from luoshi_env.policies import create_agent
from luoshi_env.sac_agent import initialize_from_bc
from luoshi_env.sac_data import BalancedReplaySampler
from serl_launcher.utils.offline_training import (
    json_value, parameter_delta, restore_snapshot, save_snapshot, tree_equal, write_json,
)


def candidates_for(model, observations, recorded):
    means = []
    for start in range(0, len(recorded), 32):
        ids = np.minimum(np.arange(start, start + 32), len(recorded) - 1)
        obs = {k: v[ids] for k, v in observations.items()}
        means.extend(np.asarray(model.sample_actions(obs, argmax=True))[:min(32, len(recorded)-start)])
    bc = np.asarray(means)
    names = ['recorded', 'bc5500', 'zero', 'bc_x2', 'bc_x4', 'bc_reversed']
    actions = [recorded, bc, np.zeros_like(bc), np.clip(2*bc, -1, 1),
               np.clip(4*bc, -1, 1), -bc]
    for amplitude in (.5, 1.):
        for axis in range(bc.shape[1]):
            for sign in (-1, 1):
                a = bc.copy()
                a[:, axis] = sign * amplitude
                names.append(f'axis{axis}_{sign:+d}_{amplitude}')
                actions.append(a)
    return names, np.stack(actions)


def ranking(model, obs, actions, names, sample_info):
    qs, gradients = [], []
    for start in range(0, len(sample_info), 32):
        ids = np.minimum(np.arange(start, start + 32), len(sample_info)-1)
        count = min(32, len(sample_info)-start)
        o = transform_observation({k: v[ids] for k, v in obs.items()}, model.inputs, model.image_keys)
        qs.append(np.asarray(score(model.agent, o, actions[:, ids]))[:, :, :count])
        gradients.append(np.asarray(action_gradient(model.agent, o, actions[1, ids]))[:count])
    q, grad = np.concatenate(qs, axis=2), np.concatenate(gradients)
    if not np.isfinite(q).all() or not np.isfinite(grad).all():
        raise FloatingPointError('Nonfinite candidate scores')
    result = {}
    for group in sorted({s['group'] for s in sample_info}):
        mask = np.array([s['group'] == group and not s['terminal'] for s in sample_info])
        result[group] = dict(observations=int(mask.sum()), candidates={})
        for i, name in enumerate(names):
            mean_gap = q[i].mean(0)[mask] - q[1].mean(0)[mask]
            min_gap = q[i].min(0)[mask] - q[1].min(0)[mask]
            dot = (grad * (actions[i]-actions[1])).sum(1)[mask]
            result[group]['candidates'][name] = dict(
                q_mean=float(q[i][:, mask].mean()), gap_vs_bc=float(mean_gap.mean()),
                above_bc=float((mean_gap > 1e-4).mean()),
                min_q_above_bc=float((min_gap > 1e-4).mean()),
                q_above_one=float((q[i][:, mask] > 1).mean()),
                gradient_positive=float((dot > 1e-6).mean()))
    return result, q, grad


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True, help='Previous frozen terminal25 experiment')
    p.add_argument('--bc-checkpoint', type=Path, required=True)
    p.add_argument('--buffers', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--steps', type=int, default=20000)
    p.add_argument('--use-operator-failures', action='store_true')
    p.add_argument('--prepare-only', action='store_true')
    p.add_argument('--split-snapshot', type=Path, help='Use the already reviewed episode partition')
    args = p.parse_args()
    if args.steps < 1:
        p.error('--steps must be positive')
    if not args.prepare_only and not args.use_operator_failures:
        p.error('Training requires confirmed --use-operator-failures reward semantics')
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    bc_meta = json.loads((args.bc_checkpoint / 'metadata.json').read_text())
    previous = json.loads((args.source / 'training/checkpoints/step_00000000/metadata.json').read_text())
    prefixes = json.loads((args.source / 'inputs/prefixes.json').read_text())['episodes']
    if bc_meta['step'] != 5500 or bc_meta['model']['inputs']['visual_history'] != 1:
        raise ValueError('Require current-frame BC5500')
    frozen = (json.loads(args.split_snapshot.read_text()) if args.split_snapshot
              else discover(args.buffers, bc_meta, previous['training_data'], prefixes))
    if args.split_snapshot:
        partition_ids = [eid for ids in frozen['groups'].values() for eid in ids]
        if len(partition_ids) != len(set(partition_ids)):
            raise ValueError('Overlapping frozen partitions')
        for group in ('demo_train', 'demo_validation', 'demo_test'):
            if frozen['groups'][group] != previous['training_data'][group]:
                raise ValueError('Changed historical expert partition')
        for eid, sha in frozen['commit_sha256'].items():
            if file_hash(args.buffers / 'commits' / (eid+'.json')) != sha:
                raise ValueError('Frozen commit changed: '+eid)
    write_json(out / 'split.json', frozen)
    if args.prepare_only:
        print({k: len(v) for k, v in frozen['groups'].items()}, flush=True)
        return
    groups, terminals, audit, selected, sample_info = {}, {}, [], [], []
    for group, ids in frozen['groups'].items():
        if group == 'demo_test':
            continue  # Preserve final BC test set, do not inspect/select on it.
        groups[group], terminals[group] = [], []
        for eid in ids:
            commit, raw = load_rows(args.buffers, eid, frozen['commit_sha256'][eid], bc_meta['contract'])
            expert = group.startswith('demo')
            prefix = prefixes[eid] if expert else dict(
                eligible=True, stop_exclusive=len(raw), outcome='failure',
                reward_source='operator_confirmed_failure_diagnostic')
            if expert and (commit['mode'] != 'demo' or commit['final']['outcome'] != 'success'):
                raise ValueError('Not a successful demo')
            if not expert and commit['final']['outcome'] != 'failure':
                raise ValueError('Not an operator failure')
            rows = prepare_rows(raw, prefix, frozen['training_ranges'], expert=expert)
            groups[group].extend(rows)
            terminals[group].append(rows[-1])
            for i in np.unique(np.linspace(0, len(rows)-1, min(8, len(rows)), dtype=int)):
                selected.append(rows[i])
                sample_info.append(dict(episode=eid, step=rows[i]['infos']['step'],
                                        group=group, terminal=bool(rows[i]['dones'])))
            audit.append(dict(episode=eid, group=group, rows=len(rows), raw_rows=len(raw),
                              terminal_reward=float(rows[-1]['rewards']), prefix=prefix,
                              action_sources=dict(Counter(r['infos']['action_source'] for r in rows))))
            print('LOADED', group, eid, len(rows), flush=True)
    write_json(out / 'data-audit.json', audit)
    model_spec = dict(bc_meta['model'], kind='sac', architecture='bc-initialized-sac-v1', seed=43,
        sac=dict(actor_lr=1e-5, critic_lr=3e-4, temperature_lr=1e-5,
                 temperature_init=.01, initial_std=.05, std_max=5.,
                 discount=.995, tau=.005, target_entropy=-bc_meta['contract']['action_shape'][0]/2))
    bc = create_agent(bc_meta['contract'], bc_meta['model'])
    state, _ = restore_snapshot(args.bc_checkpoint, bc.state)
    bc = bc.replace(state=state)
    base = initialize_from_bc(create_agent(bc_meta['contract'], model_spec), bc, initial_std=.05)
    model = InputAgent(FrozenActorSAC(state=base.state, config=base.config), base.inputs, base.image_keys)
    initial = model.state
    sampler = BalancedReplaySampler(dict(human=groups['demo_train'], online=groups['failure_train']), 16, 0.)
    validation = []
    for eid in frozen['groups']['demo_validation']:
        rows = [r for r in groups['demo_validation'] if r['infos']['episode_id'] == eid]
        validation.extend(rows[i] for i in np.linspace(0, len(rows)-1, min(32, len(rows)), dtype=int))
    obs = {k: np.stack([r['observations'][k] for r in selected]) for k in ('state', *model.image_keys)}
    recorded = np.stack([r['actions'] for r in selected])
    names, actions = candidates_for(model, obs, recorded)
    np.savez_compressed(out / 'candidate-actions.npz', actions=actions)
    write_json(out / 'candidate-samples.json', sample_info)
    train_actions = np.stack([r['actions'] for g in ('demo_train', 'failure_train') for r in groups[g]])
    support = dict(abs_component_quantiles=np.quantile(abs(train_actions), [.5, .9, .99, 1], axis=0).tolist(),
                   norm_quantiles=np.quantile(np.linalg.norm(train_actions, axis=1), [.5, .9, .99, 1]).tolist(),
                   candidate_fraction_outside_global_component_range={name:float(np.any(
                       (actions[i] < train_actions.min(0)) | (actions[i] > train_actions.max(0)), axis=1).mean())
                       for i, name in enumerate(names)},
                   caveat='Global action range is only a screen, not conditional state-action support or true counterfactual returns.')
    write_json(out / 'action-support.json', support)
    milestones = sorted({0, args.steps, *(s for s in (500, 2000, 5000, 10000, 20000) if s <= args.steps)})
    config = dict(model=model_spec, batch_size=16, terminal_fraction=0., sampling=sampler.description(),
                  steps=args.steps, milestones=milestones, backup_entropy=bool(model.config['backup_entropy']),
                  actor_frozen=True, temperature_frozen=True, alpha=float(model.agent.forward_temperature()),
                  reward='f-labelled failures=all zero terminal; demos=previous frozen visual insertion prefixes',
                  dataset_counts={k:len(v) for k,v in groups.items()},
                  bc_checkpoint=str(args.bc_checkpoint.resolve()), bc_sha256=bc_meta['state_sha256'],
                  source=str(args.source.resolve()), script_sha256=file_hash(Path(__file__)),
                  hardware_used=False, deployable=False)
    write_json(out / 'config.json', config)
    counts = Counter()
    evaluations = []
    rng = np.random.default_rng(43)
    began = time.monotonic()

    def inspect(step):
        for name in ('actor', 'temperature'):
            if not tree_equal(initial.params['modules_'+name], model.state.params['modules_'+name]):
                raise AssertionError('Frozen parameters changed')
            if not tree_equal(initial.opt_states[name], model.state.opt_states[name]):
                raise AssertionError('Frozen optimizer changed')
        ranks, q, grad = ranking(model, obs, actions, names, sample_info)
        result = dict(step=step, terminal=terminal_metrics(model, terminals), ranking=ranks,
                      validation=evaluate(model, validation, 16),
                      alpha=float(model.agent.forward_temperature()), actor_and_temperature_frozen=True)
        evaluations.append(result)
        np.savez_compressed(out / f'scores-{step}.npz', q=q, gradient=grad)
        write_json(out / 'evaluation.json', evaluations)
        checkpoint = save_snapshot(out / 'checkpoints', model.state, dict(model=model_spec, contract=bc_meta['contract'],
            parent=str(args.bc_checkpoint.resolve()), diagnostic_only=True, deployable=False,
            training_config=config, data_split=frozen, data_rng=rng.bit_generator.state, evaluation=result))
        from luoshi_env.framewise_evaluation import record_checkpoint_metrics
        record_checkpoint_metrics(model, groups['demo_validation'], checkpoint,
                                  out/'framewise'/checkpoint.name)
        print('EVALUATED', step, result['terminal'], flush=True)

    inspect(0)
    with (out / 'metrics.jsonl').open('x') as log:
        for step in range(1, args.steps+1):
            rows = sampler.sample(rng)
            counts['samples'] += len(rows)
            counts['terminal_success'] += sum(bool(r['dones']) and r['rewards'] == 1 for r in rows)
            counts['terminal_failure'] += sum(bool(r['dones']) and r['rewards'] == 0 for r in rows)
            counts['batches_without_terminal'] += int(not any(r['dones'] for r in rows))
            model, metrics = model.update(batch(rows))
            jax.block_until_ready(metrics)
            if step % 50 == 0 or step == args.steps:
                values = json_value(metrics)
                if not all(np.isfinite(np.asarray(x)).all() for x in jax.tree_util.tree_leaves(values)):
                    raise FloatingPointError('Nonfinite training metric')
                log.write(json.dumps(dict(step=step, seconds=time.monotonic()-began, metrics=values))+'\n')
                log.flush()
                write_json(out / 'progress.json', dict(status='training', step=step, target=args.steps,
                           seconds=time.monotonic()-began, sampling_counts=dict(counts)))
            if step in milestones:
                inspect(step)
    for eid, sha in frozen['commit_sha256'].items():
        if file_hash(args.buffers / 'commits' / (eid+'.json')) != sha:
            raise ValueError('Input commit changed during diagnostic: '+eid)
    report = dict(status='completed', config=config, evaluation=evaluations,
                  sampling_counts=dict(counts), seconds=time.monotonic()-began,
                  critic_parameter_delta=parameter_delta(initial.params['modules_critic'], model.state.params['modules_critic']),
                  hardware_used=False, deployable=False,
                  limitations='Single seed; conditional OOD action returns are unobserved. Frozen actor action errors cannot measure critic improvement.')
    write_json(out / 'report.json', report)
    write_json(out / 'progress.json', dict(status='completed', step=args.steps, target=args.steps))
    print('COMPLETE', out, flush=True)


if __name__ == '__main__':
    main()
