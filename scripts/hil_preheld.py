#!/usr/bin/env python3
"""One entry point for preheld demos, data verification, BC and online HIL-SERL."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
for package in ('serl_robot_infra', 'serl_launcher', 'examples'):
    sys.path.insert(0, str(ROOT/package))
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')

import numpy as np

from usb_insertion.hil_contract import CAMERAS, contract, digest, file_digest, load_config
from usb_insertion.hil_controls import InjectedKeys
from usb_insertion.hil_data import episode_transitions, export_dataset
from usb_insertion.hil_env import OperatorExit, PreheldHILEnv
from usb_insertion.recording import atomic_json


def checked_config(args):
    config = load_config(args.config)
    if config['backend']=='fr3':
        config = load_config(args.config, live=True)
    if getattr(args, 'output', None):
        config['output_dir'] = str(args.output.resolve())
    return config


def require_execution(args, config):
    if config['backend']=='fr3' and not args.execute:
        raise ValueError('Live motion requires --execute; check/export/train never move the robot')
    if args.scripted and config['backend']!='synthetic':
        raise ValueError('--scripted is only available for synthetic plumbing checks')


def init(args):
    config = json.loads((ROOT/'configs/hil_preheld/fr3.example.json').read_text())
    config['task'] = args.task
    config['task_version'] = f'connector-{args.task}-v1'
    config['native_dir'] = str(ROOT/'runs/fr3_usb_insert')
    config['output_dir'] = str(ROOT/f'runs/hil_preheld/{args.task}/episodes')
    config['limits_path'] = str(args.output.parent.resolve()/'fr3_hil_insertion_limits.json')
    if args.acquisition:
        previous = json.loads(args.acquisition.read_text())
        for key in ('EE_T_TCP', 'wrench_bias_K', 'rois', 'hold_button_index', 'stop_button_index'):
            if key in previous:
                config[key] = previous[key]
        config['cameras']['wrist_1']['serial'] = previous.get('d405_serial')
        config['cameras']['side_policy']['serial'] = previous.get('zed_serial')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    atomic_json(args.output, config)
    print(f'Created {args.output}; fill wrist_2, gripper, calibration and reviewed insertion limits. No hardware accessed.')


def check(args):
    config = checked_config(args)
    result = dict(ok=True, backend=config['backend'], task=config['task'],
                  contract_sha256=digest(contract(config)), cameras=list(CAMERAS),
                  action_shape=[6], state_shape=[1,19], hardware_opened=False,
                  episode_steps=round(config['max_episode_seconds']*20),
                  approximate_two_replay_image_GiB=2*config.get('training',{}).get('replay_buffer_capacity',50000)*3*128*128*3/2**30)
    if config['backend']=='fr3':
        binary = Path(config['native_dir'])/'native/fr3_usb_bridge'
        if not binary.is_file():
            raise FileNotFoundError(binary)
        result['native_binary_exists'] = True
    print(json.dumps(result, indent=2))


def collect(args):
    config = checked_config(args)
    require_execution(args, config)
    keys = InjectedKeys() if args.scripted else None
    env = PreheldHILEnv(config, mode='collect', keys=keys)
    completed = 0
    successes = 0
    try:
        while (successes < args.successes if args.successes else completed < args.episodes):
            if keys:
                keys.push('s')
            obs, _ = env.reset()
            for step in range(round(config['max_episode_seconds']*20)):
                if keys:
                    # Physical-release packet, then held movement, then explicit label.
                    buttons = [0, 0]
                    buttons[config['hold_button_index']] = int(step > 0)
                    env.backend.buttons = tuple(buttons)
                    env.backend.mouse_action = np.array([.1, 0, 0, 0, 0, 0]) if step > 0 else np.zeros(6)
                    if step == 7:
                        keys.push('y')
                obs, reward, done, truncated, info = env.step(np.zeros(6, np.float32))
                if done or truncated:
                    completed += 1
                    successes += int(bool(reward))
                    break
    except (OperatorExit, KeyboardInterrupt) as error:
        print(str(error) or 'Operator interrupt')
    finally:
        env.close()
    print(f'Completed {completed} labelled episodes, {successes} successes; inspect {config["output_dir"]}')


def dataset_check(dataset, config):
    manifest_path = Path(dataset)/'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    if manifest['status']!='passed' or manifest['contract_sha256'] != digest(contract(config)):
        raise ValueError('Dataset task/calibration/controller contract differs from current configuration')
    for split, item in manifest['bc_exports'].items():
        if file_digest(Path(dataset)/item['file']) != item['sha256']:
            raise ValueError('Dataset hash changed: '+split)
    train = manifest['bc_exports']['train']
    if train['transitions'] + len(train['episodes']) + 2 >= config.get('training',{}).get('replay_buffer_capacity',50000):
        raise ValueError('Initial demonstrations exceed replay capacity; increase capacity before training')
    return manifest


def run_contract(run_dir, config, manifest):
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir/'hil_contract.json'
    identity = dict(contract_sha256=digest(contract(config)), contract=contract(config),
                    initial_train_sha256=manifest['bc_exports']['train']['sha256'])
    if path.exists():
        if json.loads(path.read_text()) != identity:
            raise ValueError('Run directory belongs to a different task/dataset')
    else:
        atomic_json(path, identity)


def launch(args):
    config = checked_config(args)
    manifest = dataset_check(args.dataset, config)
    os.environ['HIL_PREHELD_CONFIG'] = str(args.config.resolve())
    os.environ['PYTHONPATH'] = os.pathsep.join([str(ROOT/'examples'), str(ROOT/'serl_launcher'),
        str(ROOT/'serl_robot_infra'), os.environ.get('PYTHONPATH','')])
    if args.command=='bc':
        command = [str(ROOT/'examples/train_bc.py'), '--exp_name=hil_preheld',
            '--demo_path='+str(args.dataset/'train.pkl'), '--validation_path='+str(args.dataset/'validation.pkl'),
            '--bc_checkpoint_path='+str(args.run_dir), '--train_steps='+str(args.steps), '--debug']
    else:
        if args.command=='actor':
            require_execution(args, config)
            if args.execute:
                os.environ['HIL_PREHELD_EXECUTE'] = '1'
            if args.scripted:
                os.environ['HIL_PREHELD_SCRIPTED'] = '1'
        run_contract(args.run_dir, config, manifest)
        command = [str(ROOT/'examples/train_rlpd.py'), '--exp_name=hil_preheld', '--'+args.command,
            '--checkpoint_path='+str(args.run_dir), '--demo_path='+str(args.dataset/'train.pkl'),
            '--max_steps='+str(args.steps), '--ip='+args.learner_host,
            '--trainer_port='+str(args.trainer_port), '--broadcast_port='+str(args.broadcast_port),
            '--completion_timeout=7200', '--debug']
    print('Launching: '+ ' '.join(command), flush=True)
    os.execv(sys.executable, [sys.executable, *command])


def load_policy(args, config, env):
    # All model creation, restore and JIT happen before the first control session.
    args.checkpoint = args.checkpoint.resolve()
    from serl_launcher.utils.tensorflow_utils import configure_tensorflow_cpu
    configure_tensorflow_cpu()
    import jax
    from serl_launcher.utils.launcher import make_bc_agent, make_sac_pixel_agent
    from serl_launcher.utils.offline_training import restore_snapshot
    from flax.training import checkpoints
    sample = dict(env.observation_space.sample())
    if (args.checkpoint/'metadata.json').is_file():
        meta = json.loads((args.checkpoint/'metadata.json').read_text())
        model = meta['config']
        if model['exp_name']!='hil_preheld' or model['train']['sha256'] != args.manifest['bc_exports']['train']['sha256']:
            raise ValueError('BC snapshot is not from this task/dataset')
        agent = make_bc_agent(model['seed'], sample, np.zeros(6,np.float32), image_keys=model['image_keys'],
            encoder_type=model['encoder_type'], proprioception=model.get('proprioception'),
            loss=model.get('bc_loss','nll'), dropout_rate=model.get('dropout_rate',.25),
            learning_rate=model.get('learning_rate',3e-4), decay_steps=model.get('decay_steps',0),
            image_augmentation=model.get('image_augmentation',True))
        state, _ = restore_snapshot(args.checkpoint, agent.state)
    else:
        stored = json.loads((args.checkpoint/'hil_contract.json').read_text())
        if (stored['contract_sha256'] != digest(contract(config))
                or stored['initial_train_sha256'] != args.manifest['bc_exports']['train']['sha256']):
            raise ValueError('SAC checkpoint contract differs')
        if args.checkpoint_step is None:
            raise ValueError('SAC evaluation requires --checkpoint-step to freeze a specific version')
        if not (args.checkpoint/f'checkpoint_{args.checkpoint_step}').exists():
            raise FileNotFoundError('Requested SAC checkpoint does not exist')
        agent = make_sac_pixel_agent(42, sample, np.zeros(6,np.float32), image_keys=CAMERAS,
            encoder_type=config.get('training',{}).get('encoder_type','resnet-pretrained'))
        state = checkpoints.restore_checkpoint(str(args.checkpoint), agent.state, step=args.checkpoint_step)
    agent = agent.replace(state=state)
    jax.block_until_ready(agent.sample_actions(sample, argmax=True))
    env.policy_version = int(state.step)
    return lambda obs: np.asarray(jax.device_get(agent.sample_actions(obs, argmax=True)))


def evaluate(args):
    config = checked_config(args)
    require_execution(args, config)
    args.manifest = dataset_check(args.dataset, config)
    env = PreheldHILEnv(config, mode='evaluate')
    if args.scripted:
        from usb_insertion.hil_controls import ScriptedOperator
        env.keys = ScriptedOperator(env)
    policy = load_policy(args, config, env)
    results = []
    attempts = 0
    try:
        for _ in range(args.episodes):
            obs, _ = env.reset()
            attempts += 1
            while True:
                obs, reward, done, truncated, info = env.step(policy(obs))
                if done or truncated:
                    results.append(dict(episode=env.last_episode.name, success=bool(reward), assisted=info['assisted'],
                                        steps=env.steps, human_steps=env.human_steps))
                    break
    except (OperatorExit, KeyboardInterrupt):
        pass
    finally:
        env.close()
        directory = Path(config['output_dir'])
        directory.mkdir(parents=True, exist_ok=True)
        report = dict(checkpoint=str(args.checkpoint), checkpoint_step=args.checkpoint_step,
            episodes=results, completed=len(results), attempts=attempts,
            aborted_attempts=attempts-len(results),
            assisted_attempts=sum(r['assisted'] for r in results),
            autonomous_successes=sum(r['success'] and not r['assisted'] for r in results),
            assisted_successes=sum(r['success'] and r['assisted'] for r in results),
            autonomous_success_rate=(sum(r['success'] and not r['assisted'] for r in results)/attempts if attempts else None))
        atomic_json(directory/('evaluation-'+str(time.time_ns())+'.json'), report)
        print(json.dumps(report, indent=2))


def preview(rows, destination):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(4, 3, figsize=(12, 11), constrained_layout=True)
    for row, index in enumerate((0, len(rows)//2, len(rows)-1)):
        record = rows[index]
        for col, key in enumerate(CAMERAS):
            axes[row,col].imshow(record['observations'][key][0])
            axes[row,col].set_title(f'{key} | step {index} | {record["infos"]["action_source"]}')
            axes[row,col].axis('off')
    actions = np.stack([r['actions'] for r in rows])
    t = np.arange(len(rows))/20
    for col, indices in enumerate(((0,1,2),(3,4,5),())):
        ax = axes[3,col]
        if indices:
            for axis in indices:
                ax.plot(t, actions[:,axis], label=('x','y','z','rx','ry','rz')[axis])
            ax.set_ylim(-1.05,1.05)
            ax.legend()
            ax.set_ylabel('Normalized command')
        else:
            ax.step(t, [r['infos']['action_source']=='human' for r in rows], where='post', label='Human')
            ax.plot(t, [r['rewards'] for r in rows], label='Reward')
            ax.legend()
        ax.set_xlabel('Nominal time (s, 20 Hz)')
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    fig.savefig(destination, dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('init')
    p.add_argument('--task', choices=['insert','unplug'], default='insert')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--acquisition', type=Path)
    for name in ('check','collect','bc','learner','actor','evaluate'):
        p = sub.add_parser(name)
        p.add_argument('--config', type=Path, required=True)
        if name in ('collect','actor','evaluate'):
            p.add_argument('--execute', action='store_true')
            p.add_argument('--scripted', action='store_true', help='Offline synthetic collect/actor/evaluate checks only')
        if name in ('collect','evaluate'):
            p.add_argument('--output', type=Path)
            p.add_argument('--episodes', type=int, default=40 if name=='collect' else 20)
        if name=='collect':
            p.add_argument('--successes', type=int, default=0, help='Collect until N successes; overrides episode attempt count')
        if name in ('bc','learner','actor','evaluate'):
            p.add_argument('--dataset', type=Path, required=True)
        if name in ('bc','learner','actor'):
            p.add_argument('--run-dir', type=Path, required=True)
            p.add_argument('--steps', type=int, default=10000 if name=='bc' else 1000000)
        if name in ('learner','actor'):
            p.add_argument('--learner-host', default='127.0.0.1')
            p.add_argument('--trainer-port', type=int, default=5588)
            p.add_argument('--broadcast-port', type=int, default=5589)
        if name=='evaluate':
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
    p.add_argument('--preview', type=Path, help='Write a three-camera contact sheet and action/source plots')
    p = sub.add_parser('summary')
    p.add_argument('--episodes-dir', type=Path, required=True)
    args = parser.parse_args()
    if getattr(args,'episodes',1) < 1 or getattr(args,'steps',1) < 1:
        parser.error('episodes/steps must be positive')
    if getattr(args,'successes',0) < 0:
        parser.error('successes must be nonnegative')
    if args.command=='init':
        init(args)
    elif args.command=='check':
        check(args)
    elif args.command=='collect':
        collect(args)
    elif args.command=='export':
        result = export_dataset([p for p in args.episodes_dir.iterdir() if (p/'session.json').is_file()], args.output,
            validation_episodes=args.validation_episodes, test_episodes=args.test_episodes, allow_synthetic=args.allow_synthetic)
        print(json.dumps({k: {'episodes':len(v['episodes']), 'transitions':v['transitions']}
                          for k,v in result['bc_exports'].items()}, indent=2))
    elif args.command=='inspect':
        session, final, rows = episode_transitions(args.episode, allow_synthetic=args.allow_synthetic)
        print(json.dumps(dict(episode=session['episode_id'], outcome=final['outcome'], steps=len(rows),
            human_steps=sum(r['infos']['action_source']=='human' for r in rows),
            contract_sha256=session['contract_sha256']), indent=2))
        if args.preview:
            preview(rows, args.preview)
            print('Preview: '+str(args.preview))
    elif args.command=='summary':
        counts = Counter()
        for path in args.episodes_dir.glob('*/session.json'):
            session = json.loads(path.read_text())
            final_path = path.with_name('episode.json')
            outcome = json.loads(final_path.read_text())['outcome'] if final_path.exists() else 'interrupted'
            counts[(session.get('mode','legacy'), outcome)] += 1
        print(json.dumps({mode+'/'+outcome: count for (mode,outcome),count in sorted(counts.items())},indent=2))
    elif args.command=='evaluate':
        evaluate(args)
    else:
        launch(args)


if __name__=='__main__':
    main()
