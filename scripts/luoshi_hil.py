#!/usr/bin/env python3
"""AR-5 dual-arm HIL: check, teleoperate, collect, train, resume and evaluate.

No hardware is opened by check/export/inspect/training. Live operation requires
--execute and a reviewed configuration. Synthetic records remain segregated.
"""

import argparse
from collections import Counter
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
for package in ('serl_robot_infra', 'serl_launcher', 'examples'):
    sys.path.insert(0, str(ROOT / package))
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')

import numpy as np

from luoshi_env.contract import CAMERAS, SCHEMA, TASK_LAYOUTS, contract, digest, file_digest, load_config, spaces
from luoshi_env.controls import ScriptedOperator
from luoshi_env.data import episode_transitions, export_dataset
from luoshi_env.env import DualHILEnv, OperatorExit
from usb_insertion.recording import atomic_json, _sync_directory


EXPERIMENT = 'luoshi_dual_hil'


def checked_config(args, *, live=False):
    config = load_config(args.config, live=live)
    if getattr(args, 'output', None):
        config['output_dir'] = str(args.output.resolve())
    return config


def runtime_config(args):
    config = checked_config(args)
    if args.scripted and config['backend'] != 'synthetic':
        raise ValueError('--scripted is reserved for synthetic diagnostics')
    if config['backend'] == 'ar5':
        if not args.execute:
            raise ValueError('Live operation requires --execute; use check for offline validation')
        config = checked_config(args, live=True)
    return config


@contextmanager
def execution_scope(args, config):
    """Authorize only this explicitly requested in-process hardware operation."""
    previous = os.environ.pop('LUOSHI_HIL_EXECUTE', None)
    try:
        if config['backend'] == 'ar5':
            if not args.execute:
                raise ValueError('Live operation requires --execute')
            os.environ['LUOSHI_HIL_EXECUTE'] = '1'
        yield
    finally:
        os.environ.pop('LUOSHI_HIL_EXECUTE', None)
        if previous is not None:
            os.environ['LUOSHI_HIL_EXECUTE'] = previous


def init(args):
    name = 'synthetic.json' if args.backend == 'synthetic' else 'ar5.example.json'
    config = json.loads((ROOT / 'configs/luoshi_dual_hil' / name).read_text())
    config['task'] = args.task
    config['task_version'] = f'luoshi-{args.task}-v1'
    if args.layout != 'dual_preheld':
        config.update(task_layout=args.layout, table_top_z_m=.72,
                      task_version=f'luoshi-{args.layout}-{args.task}-v1')
    config['output_dir'] = str(ROOT / 'runs/luoshi_hil' / args.task / 'episodes')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    atomic_json(args.output, config)
    print(f'Created {args.output}. Check calibration, devices and gripper wiring; no hardware accessed.')


def check(args):
    config = checked_config(args, live=args.live)
    actions, observations = spaces(config)
    capacity = config.get('training', {}).get('replay_buffer_capacity', 50000)
    result = dict(ok=True, backend=config['backend'], task=config['task'], schema=SCHEMA,
                  task_layout=config.get('task_layout', 'dual_preheld'),
                  contract_sha256=digest(contract(config)), cameras=list(CAMERAS),
                  action_shape=list(actions.shape), state_shape=list(observations['state'].shape),
                  hardware_opened=False, live_config_validated=args.live,
                  episode_steps=round(config['max_episode_seconds'] * config['policy_hz']),
                  approximate_two_replay_image_GiB=2 * capacity * len(CAMERAS) * 128 * 128 * 3 / 2**30)
    print(json.dumps(result, indent=2))


def collect(args):
    config = runtime_config(args)
    with execution_scope(args, config):
        return _collect(args, config)


def _collect(args, config):
    env = DualHILEnv(config, mode='teleop' if args.command == 'teleop' else 'collect')
    if args.scripted:
        env.keys = ScriptedOperator(env)
    completed = successes = 0
    try:
        while successes < args.successes if args.successes else completed < args.episodes:
            env.reset()
            while True:
                _, reward, done, truncated, _ = env.step(np.zeros(env.action_space.shape, np.float32))
                if done or truncated:
                    completed += 1
                    successes += int(bool(reward))
                    break
    except (OperatorExit, KeyboardInterrupt) as error:
        print(str(error) or 'Operator interrupt')
    finally:
        env.close()
    print(json.dumps(dict(completed=completed, successes=successes, output=config['output_dir'],
                          mode=args.command, synthetic=config['backend'] == 'synthetic'), indent=2))


def dataset_check(dataset, config):
    """Check the complete manifest before any pickle loading or model operation."""
    dataset = Path(dataset).resolve()
    manifest = json.loads((dataset / 'manifest.json').read_text())
    if (manifest.get('status') != 'passed' or manifest.get('schema') != SCHEMA
            or manifest.get('contract_sha256') != digest(contract(config))
            or digest(manifest.get('contract')) != manifest['contract_sha256']
            or manifest.get('synthetic') != (config['backend'] == 'synthetic')):
        raise ValueError('Dataset robot/task/calibration/backend contract differs')
    exports = manifest.get('bc_exports', {})
    if set(exports) != {'train', 'validation', 'test'}:
        raise ValueError('Dataset must contain train, validation and test splits')
    seen = set()
    for split, item in exports.items():
        if item.get('file') != split + '.pkl':
            raise ValueError('Dataset split filename is not canonical: ' + split)
        if file_digest(dataset / item['file']) != item.get('sha256'):
            raise ValueError('Dataset hash changed: ' + split)
        ids = [episode['episode_id'] for episode in item.get('episodes', [])]
        if (not ids or len(ids) != len(set(ids)) or seen.intersection(ids)
                or type(item.get('transitions')) is not int or item['transitions'] < 1):
            raise ValueError('Empty or overlapping dataset splits')
        seen.update(ids)
    train = exports['train']
    if train['transitions'] + len(train['episodes']) + 2 >= config.get('training', {}).get('replay_buffer_capacity', 50000):
        raise ValueError('Initial demonstrations exceed replay capacity; increase capacity before training')
    return manifest


def identity(config, manifest, kind='sac'):
    actions, observations = spaces(config)
    return dict(format='luoshi-hil-run-v1', model_kind=kind, experiment=EXPERIMENT,
                contract_sha256=digest(contract(config)), contract=contract(config),
                initial_train_sha256=manifest['bc_exports']['train']['sha256'],
                image_keys=list(CAMERAS), action_shape=list(actions.shape),
                state_shape=list(observations['state'].shape),
                encoder_type=config.get('training', {}).get('encoder_type', 'resnet-pretrained'),
                discount=config.get('training', {}).get('discount', .97))


def run_contract(run_dir, config, manifest, *, kind='sac', completed_bc=False):
    """Lock identity creation so actor/learner cannot race into conflicting runs."""
    run_dir = Path(run_dir)
    created = []
    cursor = run_dir
    while not cursor.exists():
        created.append(cursor)
        cursor = cursor.parent
    run_dir.mkdir(parents=True, exist_ok=True)
    for directory in reversed(created):
        _sync_directory(directory.parent)
    value = identity(config, manifest, kind)
    path = run_dir / 'hil_contract.json'
    with (run_dir / '.hil_contract.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            if json.loads(path.read_text()) != value:
                raise ValueError('Run directory belongs to a different task/dataset/model')
        else:
            existing = [p for p in run_dir.iterdir() if p.name != '.hil_contract.lock']
            if existing and not completed_bc:
                raise ValueError('Existing run has no verified identity; use a new run directory')
            atomic_json(path, value)
    return value


def verify_checkpoint(checkpoint, checkpoint_step, config, manifest):
    """Validate identity and hashes before importing JAX or creating an environment."""
    checkpoint = Path(checkpoint).resolve()
    metadata = checkpoint / 'metadata.json'
    if metadata.is_file():
        meta = json.loads(metadata.read_text())
        model = meta.get('config', {})
        if (model.get('kind') != 'bc' or model.get('exp_name') != EXPERIMENT
                or model.get('image_keys') != list(CAMERAS)
                or model.get('encoder_type') != config.get('training', {}).get('encoder_type', 'resnet-pretrained')
                or model.get('train', {}).get('schema') != SCHEMA
                or model.get('train', {}).get('sha256') != manifest['bc_exports']['train']['sha256']
                or meta.get('format') != 'serl-offline-state-v1'
                or file_digest(checkpoint / 'state.msgpack') != meta.get('state_sha256')):
            raise ValueError('BC snapshot is not from this dual-arm model/task/dataset or its hash changed')
        stored = json.loads((checkpoint.parent.parent / 'hil_contract.json').read_text())
        if stored != identity(config, manifest, 'bc'):
            raise ValueError('BC run contract differs')
        return 'bc', meta, meta['state_sha256']
    stored = json.loads((checkpoint / 'hil_contract.json').read_text())
    if stored != identity(config, manifest):
        raise ValueError('SAC checkpoint contract differs')
    if type(checkpoint_step) is not int or checkpoint_step < 0:
        raise ValueError('SAC evaluation requires a nonnegative --checkpoint-step')
    selected = checkpoint / f'checkpoint_{checkpoint_step}'
    if not selected.exists():
        raise FileNotFoundError('Requested SAC checkpoint does not exist: ' + str(selected))
    checksum = hashlib.sha256()
    files = sorted(p for p in selected.rglob('*') if p.is_file()) if selected.is_dir() else [selected]
    if not files:
        raise ValueError('SAC checkpoint is empty')
    for file in files:
        checksum.update(str(file.relative_to(selected.parent)).encode())
        checksum.update(file_digest(file).encode())
    return 'sac', None, checksum.hexdigest()


def acquire_run_role(run_dir, role):
    """Keep the returned descriptor open for the entire actor/learner lifetime."""
    if role not in ('actor', 'learner'):
        raise ValueError('Unknown training role')
    lock = (Path(run_dir) / ('.' + role + '.lock')).open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        raise RuntimeError('Another ' + role + ' already owns this run directory')
    os.set_inheritable(lock.fileno(), True)
    return lock


def launch(args):
    args.dataset = args.dataset.resolve()
    args.run_dir = args.run_dir.resolve()
    config = runtime_config(args) if args.command == 'actor' else checked_config(args)
    manifest = dataset_check(args.dataset, config)
    project_paths = [str(ROOT / name) for name in ('examples', 'serl_launcher', 'serl_robot_infra')]
    inherited_paths = os.environ.get('PYTHONPATH')
    if inherited_paths:
        project_paths.append(inherited_paths)
    env = dict(os.environ, LUOSHI_HIL_CONFIG=str(args.config.resolve()),
               PYTHONPATH=os.pathsep.join(project_paths))
    # An inherited shell flag must never authorize hardware or scripted control.
    env.pop('LUOSHI_HIL_EXECUTE', None)
    env.pop('LUOSHI_HIL_SCRIPTED', None)
    if args.command == 'bc':
        if args.run_dir.exists():
            raise FileExistsError('BC requires a new --run-dir, including when resuming')
        command = [sys.executable, str(ROOT / 'examples/train_bc.py'), '--exp_name=' + EXPERIMENT,
                   '--demo_path=' + str(args.dataset / 'train.pkl'),
                   '--validation_path=' + str(args.dataset / 'validation.pkl'),
                   '--bc_checkpoint_path=' + str(args.run_dir), '--train_steps=' + str(args.steps), '--debug']
        if args.resume_from:
            kind, _, _ = verify_checkpoint(args.resume_from, None, config, manifest)
            if kind != 'bc':
                raise ValueError('--resume-from requires an exact BC step snapshot')
            command.append('--resume_from=' + str(args.resume_from.resolve()))
        args.run_dir.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='.luoshi-bc-identity-', dir=args.run_dir.parent) as directory:
            source = Path(directory) / 'identity.json'
            atomic_json(source, identity(config, manifest, 'bc'))
            command.append('--run_identity_path=' + str(source))
            subprocess.run(command, env=env, cwd=ROOT, check=True)
        run_contract(args.run_dir, config, manifest, kind='bc')
        return
    run_contract(args.run_dir, config, manifest)
    # One actor and one learner may share a run. Duplicate roles must fail
    # before JIT compilation, networking, or opening hardware. Keep the lock
    # descriptor across exec; the OS releases it if the process exits/crashes.
    role_lock = acquire_run_role(args.run_dir, args.command)
    from luoshi_env.replay import audit_buffers
    audit_buffers(args.run_dir)
    if args.command == 'actor':
        if args.execute:
            env['LUOSHI_HIL_EXECUTE'] = '1'
        if args.scripted:
            env['LUOSHI_HIL_SCRIPTED'] = '1'
    command = [sys.executable, str(ROOT / 'examples/train_rlpd.py'), '--exp_name=' + EXPERIMENT,
               '--' + args.command, '--checkpoint_path=' + str(args.run_dir),
               '--demo_path=' + str(args.dataset / 'train.pkl'), '--max_steps=' + str(args.steps),
               '--ip=' + args.learner_host, '--trainer_port=' + str(args.trainer_port),
               '--broadcast_port=' + str(args.broadcast_port), '--completion_timeout=7200', '--debug']
    try:
        os.execve(sys.executable, command, env)
    finally:
        role_lock.close()


def load_policy(args, config, env, validated):
    kind, meta, checkpoint_hash = validated
    from serl_launcher.utils.tensorflow_utils import configure_tensorflow_cpu
    configure_tensorflow_cpu()
    import jax
    from flax.training import checkpoints
    from serl_launcher.utils.launcher import make_bc_agent, make_sac_pixel_agent
    from serl_launcher.utils.offline_training import restore_snapshot
    sample = dict(env.observation_space.sample())
    action = np.zeros(env.action_space.shape, np.float32)
    if kind == 'bc':
        model = meta['config']
        agent = make_bc_agent(model['seed'], sample, action, image_keys=model['image_keys'],
            encoder_type=model['encoder_type'], proprioception=model.get('proprioception'),
            loss=model.get('bc_loss', 'nll'), dropout_rate=model.get('dropout_rate', .25),
            learning_rate=model.get('learning_rate', 3e-4), decay_steps=model.get('decay_steps', 0),
            image_augmentation=model.get('image_augmentation', True))
        state, _ = restore_snapshot(args.checkpoint, agent.state)
    else:
        agent = make_sac_pixel_agent(42, sample, action, image_keys=CAMERAS,
            encoder_type=config.get('training', {}).get('encoder_type', 'resnet-pretrained'),
            discount=config.get('training', {}).get('discount', .97))
        state = checkpoints.restore_checkpoint(str(args.checkpoint.resolve()), agent.state, step=args.checkpoint_step)
    agent = agent.replace(state=state)
    jax.block_until_ready(agent.sample_actions(sample, argmax=True))
    env.policy_version = int(state.step)
    env.policy_checkpoint_sha256 = checkpoint_hash
    return lambda obs: np.asarray(jax.device_get(agent.sample_actions(obs, argmax=True)))


def evaluate(args):
    config = runtime_config(args)
    with execution_scope(args, config):
        return _evaluate(args, config)


def _evaluate(args, config):
    original = load_config(args.config)
    output = args.output.resolve()
    collection_root = Path(original['output_dir']).resolve()
    if output == collection_root or collection_root in output.parents:
        raise ValueError('Evaluation output must be separate from the collection/online directory')
    if output.exists():
        raise FileExistsError('Use a new evaluation output directory')
    manifest = dataset_check(args.dataset, config)
    args.checkpoint = args.checkpoint.resolve()
    validated = verify_checkpoint(args.checkpoint, args.checkpoint_step, config, manifest)
    env = DualHILEnv(config, mode='evaluate')
    results, attempts = [], 0
    try:
        if args.scripted:
            env.keys = ScriptedOperator(env)
        policy = load_policy(args, config, env, validated)
        for _ in range(args.episodes):
            # Count a requested start even if a failure occurs during reset.
            attempts += 1
            obs, _ = env.reset()
            while True:
                obs, reward, done, truncated, info = env.step(policy(obs))
                if done or truncated:
                    results.append(dict(episode=env.last_episode.name, success=bool(reward),
                                        assisted=info['assisted'], steps=env.steps, human_steps=env.human_steps))
                    break
    except (OperatorExit, KeyboardInterrupt):
        pass
    finally:
        try:
            env.close()
        finally:
            if attempts:
                output.mkdir(parents=True, exist_ok=True)
                report = dict(checkpoint=str(args.checkpoint), checkpoint_step=args.checkpoint_step,
                    checkpoint_sha256=validated[2], contract_sha256=digest(contract(config)),
                    synthetic=config['backend'] == 'synthetic', episodes=results, completed=len(results),
                    attempts=attempts, aborted_attempts=attempts - len(results),
                    assisted_attempts=sum(r['assisted'] for r in results),
                    autonomous_successes=sum(r['success'] and not r['assisted'] for r in results),
                    assisted_successes=sum(r['success'] and r['assisted'] for r in results),
                    autonomous_success_rate=sum(r['success'] and not r['assisted'] for r in results) / attempts)
                atomic_json(output / 'evaluation.json', report)
                print(json.dumps(report, indent=2))


def preview(rows, destination):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(4, 3, figsize=(12, 11), constrained_layout=True)
    for row, index in enumerate((0, len(rows) // 2, len(rows) - 1)):
        record = rows[index]
        for col, key in enumerate(CAMERAS):
            axes[row, col].imshow(record['observations'][key][0])
            axes[row, col].set_title(f'{key} | step {index} | {record["infos"]["action_source"]}')
            axes[row, col].axis('off')
    actions = np.stack([r['actions'] for r in rows])
    for col, side in enumerate(('left', 'right')):
        for axis, label in enumerate(('x', 'y', 'z', 'rx', 'ry', 'rz')):
            axes[3, col].plot(actions[:, 6 * col + axis], label=label)
        axes[3, col].set(title=side + ' normalized action', ylim=(-1.05, 1.05), xlabel='Transition')
        axes[3, col].legend()
    axes[3, 2].step(range(len(rows)), [r['infos']['action_source'] == 'human' for r in rows], where='post', label='Human')
    axes[3, 2].plot([r['rewards'] for r in rows], label='Reward')
    axes[3, 2].set_xlabel('Transition')
    axes[3, 2].legend()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    fig.savefig(destination, dpi=140)
    plt.close(fig)


def main():
    os.environ.pop('LUOSHI_HIL_EXECUTE', None)
    os.environ.pop('LUOSHI_HIL_SCRIPTED', None)
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('init')
    p.add_argument('--backend', choices=['synthetic', 'ar5'], default='ar5')
    p.add_argument('--task', choices=['insert', 'unplug'], default='insert')
    p.add_argument('--layout', choices=TASK_LAYOUTS, default='dual_preheld')
    p.add_argument('--output', type=Path, required=True)
    for name in ('check', 'teleop', 'collect', 'bc', 'learner', 'actor', 'evaluate'):
        p = sub.add_parser(name)
        p.add_argument('--config', type=Path, required=True)
        if name == 'check':
            p.add_argument('--live', action='store_true', help='Validate live readiness configuration without opening devices')
        if name in ('teleop', 'collect', 'actor', 'evaluate'):
            p.add_argument('--execute', action='store_true')
            p.add_argument('--scripted', action='store_true', help='Synthetic diagnostics only')
        if name in ('teleop', 'collect', 'evaluate'):
            p.add_argument('--output', type=Path, required=name == 'evaluate')
            p.add_argument('--episodes', type=int, default=40 if name == 'collect' else 1)
        if name in ('teleop', 'collect'):
            p.add_argument('--successes', type=int, default=0)
        if name in ('bc', 'learner', 'actor', 'evaluate'):
            p.add_argument('--dataset', type=Path, required=True)
        if name in ('bc', 'learner', 'actor'):
            p.add_argument('--run-dir', type=Path, required=True)
            p.add_argument('--steps', type=int, default=10000 if name == 'bc' else 1000000)
        if name == 'bc':
            p.add_argument('--resume-from', type=Path, help='Exact prior BC snapshot; destination run directory must be new')
        if name in ('learner', 'actor'):
            p.add_argument('--learner-host', default='127.0.0.1')
            p.add_argument('--trainer-port', type=int, default=5588)
            p.add_argument('--broadcast-port', type=int, default=5589)
        if name == 'evaluate':
            p.add_argument('--checkpoint', type=Path, required=True)
            p.add_argument('--checkpoint-step', type=int)
    p = sub.add_parser('export')
    p.add_argument('--episodes-dir', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--validation-episodes', type=int, default=5)
    p.add_argument('--test-episodes', type=int, default=5)
    p.add_argument('--allow-synthetic', action='store_true')
    p = sub.add_parser('inspect')
    p.add_argument('episode', type=Path)
    p.add_argument('--allow-synthetic', action='store_true')
    p.add_argument('--preview', type=Path)
    p = sub.add_parser('summary')
    p.add_argument('--episodes-dir', type=Path, required=True)
    args = parser.parse_args()
    if getattr(args, 'episodes', 1) < 1 or getattr(args, 'steps', 1) < 1:
        parser.error('episodes/steps must be positive')
    if getattr(args, 'successes', 0) < 0:
        parser.error('successes must be nonnegative')
    if args.command == 'init':
        init(args)
    elif args.command == 'check':
        check(args)
    elif args.command in ('collect', 'teleop'):
        collect(args)
    elif args.command == 'export':
        result = export_dataset([p for p in args.episodes_dir.iterdir() if (p / 'session.json').is_file()], args.output,
            validation_episodes=args.validation_episodes, test_episodes=args.test_episodes, allow_synthetic=args.allow_synthetic)
        print(json.dumps({k: {'episodes': len(v['episodes']), 'transitions': v['transitions']}
                          for k, v in result['bc_exports'].items()}, indent=2))
    elif args.command == 'inspect':
        session, final, rows = episode_transitions(args.episode, allow_synthetic=args.allow_synthetic)
        print(json.dumps(dict(episode=session['episode_id'], outcome=final['outcome'], steps=len(rows),
            human_steps=sum(r['infos']['action_source'] == 'human' for r in rows),
            contract_sha256=session['contract_sha256']), indent=2))
        if args.preview:
            preview(rows, args.preview)
    elif args.command == 'summary':
        counts = Counter()
        for path in args.episodes_dir.glob('*/session.json'):
            session = json.loads(path.read_text())
            end = path.with_name('episode.json')
            outcome = json.loads(end.read_text())['outcome'] if end.exists() else 'interrupted'
            counts[(session.get('mode', 'legacy'), outcome)] += 1
        print(json.dumps({mode + '/' + outcome: n for (mode, outcome), n in sorted(counts.items())}, indent=2))
    elif args.command == 'evaluate':
        evaluate(args)
    else:
        launch(args)


if __name__ == '__main__':
    main()
