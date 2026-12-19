"""MuJoCo lifecycle for the RLPD entrypoint: paced SAC, acknowledged checkpoints.

Uses the existing SAC agent, Agentlace transport and memory-efficient replay.
A commit is made only while the actor is paused and both data stores acknowledge
its cursor. Recovery discards work after that commit and starts a new episode.
"""

import copy
import hashlib
import json
from pathlib import Path
import pickle
import threading
import time

import jax
import numpy as np
from flax import serialization

from serl_launcher.utils.offline_training import (
    load_demonstrations, parameter_delta, restore_snapshot, save_snapshot,
    sha256, tree_equal, write_json,
)
from serl_launcher.utils.stage_runtime import (
    confirmed_update, close_trainer_client, close_trainer_server,
)
from serl_launcher.utils.train_utils import concat_batches


def digest(tree):
    return hashlib.sha256(serialization.to_bytes(jax.device_get(tree))).hexdigest()


def quota(count, config):
    """Updates earned by acknowledged real transitions, excluding warmup."""
    start = config['start_actor_steps']
    warmup = max(start, config['training_starts'])
    if count <= warmup:
        return config['start_updates']
    fraction = min(1., (count-warmup)/(config['actor_steps']-warmup))
    return config['start_updates'] + int(fraction*(config['learner_iterations']-config['start_updates']))


def record(path, payload):
    with Path(path).open('a') as stream:
        stream.write(json.dumps(payload, allow_nan=False)+'\n')


def load_chunks(parts):
    for part in parts:
        if sha256(part['path']) != part['sha256']:
            raise ValueError('Committed replay hash mismatch')
        with open(part['path'], 'rb') as stream:
            yield pickle.load(stream)


def checkpoint_at_barrier(root, state, metadata):
    """Repeated user resets can commit new replay before another model update."""
    path = Path(root)/f'step_{int(state.step):08d}'
    if path.exists():
        restored, _ = restore_snapshot(path, state)
        if not tree_equal(restored, state):
            raise ValueError('An existing optimizer step has different model state')
        return path
    return save_snapshot(root, state, metadata)


def verify_keyboard_buffers(buffers, parts, start_id):
    """Match corrected actions and both camera frames in the actual learner stores."""
    counts = dict(online=0, demo=0)
    for chunk in load_chunks(parts):
        for row in chunk:
            if not row['audit']['corrected'] or row['audit']['transition_id'] < start_id:
                continue
            for name, buffer in zip(counts, buffers):
                data = buffer.dataset_dict
                indices = np.flatnonzero(buffer._is_correct_index & np.all(
                    data['observations']['state'] == row['observations']['state'], axis=(1, 2)))
                matched = False
                for index in indices:
                    if index < 1:
                        continue
                    same = all(np.array_equal(data[key][index], row[key])
                               for key in ('actions', 'rewards', 'masks'))
                    same &= np.array_equal(data['next_observations']['state'][index], row['next_observations']['state'])
                    for camera in ('wrist_1', 'wrist_2'):
                        same &= np.array_equal(data['observations'][camera][index-1], row['observations'][camera][0])
                        same &= np.array_equal(data['observations'][camera][index], row['next_observations'][camera][0])
                    if same:
                        matched = True
                        break
                if not matched:
                    raise AssertionError(f'{name} missing keyboard correction {row["audit"]["transition_id"]}')
                counts[name] += 1
    return dict(status='passed', corrected_transitions_matched=counts,
                checked_fields=['actions', 'rewards', 'masks', 'state', 'next_state', 'both_camera_frame_pairs'])


def check_resume(config, commit):
    if config.get('keyboard_test', False) != commit['config'].get('keyboard_test', False):
        raise ValueError('Cannot mix synthetic and human keyboard sessions on resume')
    handoff = config.get('intervention_handoff', False)
    if handoff and not (config['intervention'] == 'keyboard' and
                        commit['config']['intervention'] in ('scripted', 'none') and
                        not config.get('keyboard_test', False)):
        raise ValueError('Handoff must continue a non-keyboard run with real keyboard input')
    for key, default in [('exp_name', 'nubelax_sim'), ('encoder_type', 'resnet-pretrained'),
                         ('reset_distribution', 'original'), ('prefill_manifest_sha256', None)]:
        if config.get(key, default) != commit['config'].get(key, default):
            raise ValueError(f'Resume configuration differs: {key}')
    for key in ('seed', 'demo_sha256', 'reward_mode', 'intervention', 'reset_seed_base',
                'batch_size', 'capacity', 'cta_ratio', 'schema', 'task_config_sha256'):
        if key == 'intervention' and handoff:
            continue
        if config[key] != commit['config'][key]:
            raise ValueError(f'Resume configuration differs: {key}')
    if (config['start_actor_steps'] != commit['actor_steps'] or
            config['start_updates'] != commit['updates']):
        raise ValueError('Resume cursors differ')


def run(role, config_path, experiment):
    config = json.loads(Path(config_path).read_text())
    root = Path(config['run_dir'])
    if config['reward_mode'] != 'oracle':
        raise ValueError('P5 smoke currently requires explicit oracle reward')
    if sha256(config['demo_path']) != config['demo_sha256']:
        raise ValueError('Demonstration changed')
    resume = json.loads(Path(config['resume_commit']).read_text()) if config.get('resume_commit') else None
    if resume:
        check_resume(config, resume)
    env_kwargs = {}
    if config.get('exp_name') == 'usb_dual_online':
        env_kwargs['task_config_path'] = config.get('task_config_path')
    if config.get('prefill_manifest') and sha256(config['prefill_manifest']) != config['prefill_manifest_sha256']:
        raise ValueError('Recovery replay manifest changed')
    env = experiment.get_environment(fake_env=role=='learner', reward_mode='oracle', **env_kwargs)
    if role == 'actor' and config.get('keyboard_mode') == 'mouse':
        env.local_episode_steps = config.get('mouse_episode_steps', 220)
    if role == 'actor' and env.config_sha256 != config['task_config_sha256']:
        raise ValueError('Actual actor task differs from the frozen training task')
    if config.get('dataset_manifest_sha256') and sha256(Path(config['demo_path']).parent/'manifest.json') != config['dataset_manifest_sha256']:
        raise ValueError('Dataset manifest changed')
    env.action_space.seed(config['seed'])
    env.observation_space.seed(config['seed'])
    from serl_launcher.utils.launcher import make_sac_pixel_agent
    # Stable zero-valued template; the initialized model is identical in both roles.
    sample = {key: np.zeros(space.shape, space.dtype) for key, space in env.observation_space.spaces.items()}
    agent = make_sac_pixel_agent(config['seed'], sample, np.zeros(6,np.float32),
                                image_keys=experiment.image_keys, encoder_type=experiment.encoder_type,
                                discount=experiment.discount)
    restore_info = None
    if resume:
        restored, metadata = restore_snapshot(resume['checkpoint'], agent.state)
        if digest(restored) != resume['state_tree_sha256']:
            raise ValueError('Restored full state differs from committed state')
        agent = agent.replace(state=restored)
        restore_info = {'complete_state_sha256':digest(restored), 'state_step':int(restored.step),
                        'checkpoint':resume['checkpoint'], 'optimizer_restored':True}
    try:
        if role == 'actor':
            actor(config, root, env, agent, resume, restore_info)
        else:
            learner(config, root, env, agent, resume, restore_info)
    finally:
        env.close()


def actor(config, root, env, agent, resume, restore_info):
    from agentlace.data.data_store import QueuedDataStore
    from agentlace.trainer import TrainerClient
    from serl_launcher.utils.launcher import make_trainer_config
    from nubelax_sim.demo_provider import ScriptedProvider

    start = time.monotonic()
    rng = jax.random.PRNGKey(config['seed'])
    if resume:
        rng = np.asarray(resume['actor_rng'], np.uint32)
    jax.block_until_ready(agent.sample_actions(env.observation_space.sample(), seed=rng))
    queues = {name:QueuedDataStore(2048) for name in ('actor_env','actor_env_intvn')}
    count = config['start_actor_steps']
    corrections = resume['corrections'] if resume else 0
    episode_index = resume['next_episode_index'] if resume else 0
    queues['actor_env'].latest_seq_id = count-1
    queues['actor_env_intvn'].latest_seq_id = corrections-1
    client = TrainerClient('actor_env','127.0.0.1',
                           make_trainer_config(config['trainer_port'],config['broadcast_port']),
                           data_stores=queues,wait_for_server=True,timeout_ms=5000)
    mailbox, lock = [], threading.Lock()
    def receive(message):
        with lock:
            mailbox[:] = [message]
    client.recv_network_callback(receive)
    network_version, network_hash = -1, None
    received = 0
    controls = window = None
    if config['intervention'] == 'keyboard':
        from nubelax_sim.intervention import KeyboardIntervention, InterventionWindow
        if config.get('keyboard_mode') == 'mouse':
            from nubelax_sim.usb_intervention import USBMouseIntervention
            controls = USBMouseIntervention(env, root/'keyboard_events.jsonl',
                                            synthetic=config.get('keyboard_test', False))
        else:
            controls = KeyboardIntervention(root/'keyboard_events.jsonl',
                                            synthetic=config.get('keyboard_test', False))
    def apply_network():
        nonlocal agent, network_version, network_hash, received
        with lock:
            message = mailbox.pop() if mailbox else None
        if message is not None:
            if digest(message['params']) != message['sha256']:
                raise ValueError('Network broadcast hash mismatch')
            agent = agent.replace(state=agent.state.replace(params=jax.device_put(message['params'])))
            network_version, network_hash = message['version'],message['sha256']
            received += 1
            record(root/'networks_received.jsonl',dict(version=network_version,sha256=network_hash,
                                                       actor_steps=count,wall_time=time.time()))
    def request(payload):
        response = client.request('send-stats',payload)
        if response is None:
            raise RuntimeError('Learner unavailable; stopping actor')
        return response
    def upload():
        if not confirmed_update(client):
            raise RuntimeError('Replay upload was not acknowledged')
    def commit_pending():
        if not pending:
            return
        # Also used for pause-reset and Esc: no additional motion is needed.
        pending[-1]['dones'] = True
        pending[-1]['audit']['checkpoint_boundary'] = True
        upload()
        path = root/'buffer'/f'transitions_{count:08d}.pkl'
        path.parent.mkdir(exist_ok=True)
        temporary = path.with_suffix('.tmp')
        with temporary.open('wb') as stream:
            pickle.dump(pending, stream, protocol=pickle.HIGHEST_PROTOCOL)
            stream.flush()
            import os
            os.fsync(stream.fileno())
        temporary.replace(path)
        descriptor = dict(path=str(path), sha256=sha256(path), count=len(pending),
                          first_id=pending[0]['audit']['transition_id'], last_id=count-1)
        request({'barrier':dict(actor_steps=count, corrections=corrections, part=descriptor,
                               next_episode_index=episode_index, actor_rng=np.asarray(rng).tolist())})
        deadline = time.monotonic()+config['timeout']
        while request({'status':True})['committed_steps'] < count:
            apply_network()
            if window:
                window.poll()
                window.draw('Saving acknowledged replay and learner checkpoint')
            if time.monotonic()>deadline:
                raise TimeoutError('Checkpoint commit deadline')
            time.sleep(.05)
        apply_network()
        pending.clear()
    deadline = time.monotonic()+config['timeout']
    try:
        while network_version < 0:
            request({'ready':True})
            apply_network()
            if time.monotonic()>deadline:
                raise TimeoutError('No initial learner network')
            time.sleep(.05)
        pending = []
        motion_start = time.monotonic()
        compute_seconds = 0.
        episode_returns = []
        lifecycle_events = set()
        obs = None
        while count < config['actor_steps']:
            if controls and getattr(controls, 'episode_finished', False):
                window.poll()
                window.draw('Episode ended. Click NEXT / RESET to continue.')
                request({'status':True})
                apply_network()
                if controls.quit or (root/'STOP').exists():
                    controls.quit = True
                    commit_pending()
                    break
                if controls.reset_requested:
                    controls.reset_requested = False
                    commit_pending()
                    controls.episode_finished = False
                else:
                    time.sleep(.05)
                    continue
            if obs is None:
                seed = config['reset_seed_base']+episode_index
                corrected_episode = config['intervention']=='scripted' and episode_index % 3 == 0
                if corrected_episode and config.get('exp_name') == 'usb_dual_online':
                    from nubelax_sim.usb_online import USBScriptedProvider
                    provider = USBScriptedProvider()
                else:
                    provider = ScriptedProvider('success',seed) if corrected_episode else None
                reset_options = None
                if config.get('reset_distribution') == 'recovery':
                    from nubelax_sim.recovery import recovery_reset_options
                    reset_options = recovery_reset_options(seed)
                if config.get('keyboard_mode') == 'mouse' and config.get('mouse_scene') == 'offset':
                    from nubelax_sim.usb_intervention import practice_reset_options
                    reset_options = practice_reset_options(seed)
                try:
                    obs, reset_info = env.reset(seed=seed, options=reset_options)
                except RuntimeError as error:
                    if (config.get('reset_distribution') != 'recovery' or
                            not str(error).startswith('Reset contains ')):
                        raise
                    record(root/'episodes.jsonl', dict(event='reset_rejected', seed=seed,
                           reason=str(error), reset_options=reset_options, wall_time=time.time()))
                    episode_index += 1
                    if episode_index >= config['actor_steps']:
                        raise RuntimeError('Recovery reset attempt budget exhausted') from error
                    continue
                episode_index += 1
                episode_return, episode_steps = 0.,0
                record(root/'episodes.jsonl',{'event':'reset','episode_index':episode_index-1,
                       'seed':seed,'source':'scripted' if provider else 'policy',
                       'active_port':reset_info.get('active_port'), 'reset_options':reset_options,
                       'wall_time':time.time()})
                if controls:
                    controls.clear('episode_reset')
                    if hasattr(controls, 'reset_target'):
                        controls.reset_target()
                    if window is None:
                        if config.get('exp_name') == 'usb_dual_online':
                            from nubelax_sim.usb_viewer import USBOnlineWindow, USBMouseWindow
                            viewer = USBMouseWindow if config.get('keyboard_mode') == 'mouse' else USBOnlineWindow
                            window = viewer(env, controls, video_path=root/'keyboard.mp4')
                        else:
                            window = InterventionWindow(env.physics, controls, video_path=root/'keyboard.mp4')
                        write_json(root/'keyboard_ready.json', dict(ready=True, synthetic=controls.synthetic))
                    if not controls.synthetic:
                        controls.paused = config.get('keyboard_mode') != 'mouse'
                        controls.log('episode_ready', paused=controls.paused)
            if window:
                window.poll()
                if controls.synthetic:
                    # Explicit test injection, never reported as human evidence.
                    controls.focused = True
                    if controls.paused:
                        controls.key('SPACE', True)
                    if config.get('keyboard_mode') == 'mouse':
                        if count % 10 == 0 or not controls.executing:
                            controls.begin_drag()
                            local = np.zeros(3)
                            local[0] = .001 if controls.local_target[0] <= 0 else -.001
                            controls.drag_target(local)
                            controls.end_drag()
                    elif count % 10 < 3:
                        controls.key('LEFT_SHIFT', True)
                        controls.key('R', True)
                    else:
                        controls.key('R', False)
                        controls.key('LEFT_SHIFT', False)
                    if config.get('keyboard_test_lifecycle') and count not in lifecycle_events:
                        lifecycle_events.add(count)
                        if count == 50:
                            window._focus_callback(window.window, False)
                            before = env.physics.data.time
                            for _ in range(6):
                                window.draw('SYNTHETIC focus/pause test')
                                time.sleep(.05)
                            assert env.physics.data.time == before and controls.paused
                            assert not controls.keys and controls.sample() is None
                            window._focus_callback(window.window, True)
                            assert controls.paused
                            record(root/'keyboard_lifecycle.jsonl', dict(event='focus_pause',
                                   physics_time_before=before, physics_time_after=env.physics.data.time,
                                   remained_paused_on_focus_gain=True, synthetic=True))
                            controls.key('SPACE', True)
                        elif count == 80:
                            controls.key('SPACE', True)
                            controls.key('BACKSPACE', True)
                            record(root/'keyboard_lifecycle.jsonl', dict(event='paused_reset', count=count, synthetic=True))
                        elif count == 150:
                            controls.key('ESCAPE', True)
                            record(root/'keyboard_lifecycle.jsonl', dict(event='early_exit', count=count, synthetic=True))
                while (controls.paused or getattr(controls, 'waiting_for_motion', False)) and not controls.quit:
                    window.poll()
                    if (root/'STOP').exists():
                        controls.quit = True
                        controls.clear('external_stop')
                        break
                    if config.get('keyboard_mode') == 'mouse':
                        window.draw('PAUSED: click RUN to move; dragging only previews' if controls.paused else
                                    'READY: drag MOVE XY / DEPTH to move the arm')
                    else:
                        window.draw('Space to start | reset seed ' + str(seed))
                    request({'status':True})
                    apply_network()
                    if controls.reset_requested:
                        controls.reset_requested = False
                        commit_pending()
                        obs = None
                        break
                    time.sleep(.05)
                if controls.quit or (root/'STOP').exists():
                    commit_pending()
                    break
                if obs is None:
                    continue
            tick = time.monotonic()
            apply_network()
            rng,key = jax.random.split(rng)
            proposed = np.asarray(agent.sample_actions(obs,seed=key))
            if provider:
                env.set_intervention(provider.action(env),source='scripted')
            if controls:
                window.poll()
                if controls.paused or controls.quit:
                    continue
                correction = controls.sample()
                if getattr(controls, 'manual_mode', False) and correction is None:
                    continue
                if correction is not None:
                    env.set_intervention(correction, source='human')
            next_obs,reward,terminated,truncated,info = env.step(proposed)
            count += 1
            boundary = count % config['buffer_period']==0 or count==config['actor_steps'] or (root/'STOP').exists()
            # A checkpoint is an explicit external truncation; preserve bootstrap.
            done = bool(terminated or truncated or (boundary and config.get('keyboard_mode') != 'mouse'))
            transition = dict(observations=obs,next_observations=next_obs,
                              actions=info['executed_action'],rewards=reward,
                              masks=float(not terminated),dones=done or controls is not None)
            if not np.isfinite(transition['actions']).all():
                raise FloatingPointError('Nonfinite executed action')
            corrected = 'intervene_action' in info
            if corrected:
                np.testing.assert_array_equal(info['intervene_action'],transition['actions'])
            transition['audit'] = dict(transition_id=count-1,episode_seed=seed,corrected=corrected,
                policy_version=network_version,policy_sha256=network_hash,proposed_action=proposed,
                terminated=terminated,truncated=truncated,checkpoint_boundary=boundary,
                replay_frame_boundary=controls is not None,
                reason=info['termination_reason'],succeed=info['succeed'],peak_force=info['peak_force'],
                active_port=info.get('active_port'),
                physical_substeps=info['substeps'],
                observation_timestamp_ns=reset_info['observation_timestamp_ns'] if episode_steps==0 else previous_timestamp,
                next_observation_timestamp_ns=info['observation_timestamp_ns'])
            transition['audit']['intervention_source'] = info['intervention_source']
            if controls:
                transition['audit'].update(controls.audit(), video_frame=window.frame_count)
                window.draw(f'transition {count} | policy v{network_version} | {info["termination_reason"]}', record=True)
            queues['actor_env'].insert(transition)
            if corrected:
                corrections += 1
                queues['actor_env_intvn'].insert(dict(transition,dones=True))
            pending.append(transition)
            episode_return += reward
            episode_steps += 1
            previous_timestamp = info['observation_timestamp_ns']
            compute_seconds += time.monotonic()-tick
            obs = next_obs
            if done:
                if controls:
                    controls.clear('episode_end')
                    if config.get('keyboard_mode') == 'mouse' and not controls.synthetic:
                        controls.episode_finished = True
                        controls.paused = True
                record(root/'episodes.jsonl',dict(event='end',seed=seed,steps=episode_steps,
                       corrected=corrected,physical_reason=info['termination_reason'],
                       checkpoint_boundary=boundary,return_=episode_return,wall_time=time.time()))
                episode_returns.append(episode_return)
                obs = None
            if count % 50 == 0 or boundary:
                upload()
                request({'progress':count,'received_version':network_version})
                write_json(root/'actor_progress.json',dict(steps=count,corrections=corrections,
                           received_networks=received,version=network_version,wall_time=time.time()))
            if boundary:
                commit_pending()
                if (root/'STOP').exists():
                    break
            if controls and hasattr(controls, 'after_step'):
                controls.after_step()
            due = motion_start+(count-config['start_actor_steps'])*config['actor_period_s']
            period = .1 if config.get('keyboard_mode') == 'mouse' else .05
            time.sleep(max(0, (tick+period if controls else due)-time.monotonic()))
        upload()
        request({'done':True})
        summary = dict(status='passed',steps=count-config['start_actor_steps'],total_steps=count,
                       corrections=corrections,received_networks=received,last_version=network_version,
                       seconds=time.monotonic()-start,active_compute_seconds=compute_seconds,
                       motion_wall_seconds=time.monotonic()-motion_start,
                       completed_or_checkpoint_episodes=len(episode_returns),restore=restore_info)
        if controls:
            summary.update(keyboard_segments=controls.segment_id, synthetic=controls.synthetic,
                           video_frames=window.frame_count if window else 0,
                           stopped_by_user=controls.quit)
        write_json(root/'actor_summary.json',summary)
    finally:
        if window:
            window.close()
        close_trainer_client(client)


def learner(config, root, env, agent, resume, restore_info):
    from agentlace.trainer import TrainerServer
    from serl_launcher.data.data_store import MemoryEfficientReplayBufferDataStore
    from serl_launcher.utils.launcher import make_trainer_config

    start = time.monotonic()
    buffers = [MemoryEfficientReplayBufferDataStore(env.observation_space,env.action_space,
               capacity=config['capacity'],image_keys=('wrist_1','wrist_2')) for _ in range(2)]
    online,demo = buffers
    online.seed(config['seed']+1);demo.seed(config['seed']+2)
    demonstrations,provenance = load_demonstrations(config['demo_path'],expected_split='train')
    for row in demonstrations:
        demo.insert(row)
    del demonstrations
    prefilled_transitions = 0
    if config.get('prefill_manifest'):
        from nubelax_sim.recovery import load_recovery_replay
        for rows in load_recovery_replay(config['prefill_manifest']):
            for row in rows:
                online.insert(row)
                prefilled_transitions += 1
    parts = list(resume['parts']) if resume else []
    for rows in load_chunks(parts):
        for row in rows:
            online.insert(row)
            if row['audit']['corrected']:
                demo.insert(dict(row,dones=True))
    if resume:
        online.np_random.bit_generator.state = resume['replay_rng'][0]
        demo.np_random.bit_generator.state = resume['replay_rng'][1]
    progress = {'ready':False,'barrier':None,'done':False,'committed_steps':config['start_actor_steps'],
                'heartbeat':time.monotonic()}
    lock = threading.Lock()
    def callback(kind,payload):
        with lock:
            progress['heartbeat'] = time.monotonic()
            for name in ('ready','barrier','done'):
                if name in payload:
                    progress[name] = payload[name]
            return {'committed_steps':progress['committed_steps']}
    server = TrainerServer(make_trainer_config(config['trainer_port'],config['broadcast_port']),request_callback=callback)
    server.register_data_store('actor_env',online)
    server.register_data_store('actor_env_intvn',demo)
    server.last_update_id_map.update(actor_env=config['start_actor_steps']-1,
                                    actor_env_intvn=(resume['corrections'] if resume else 0)-1)
    server.start(threaded=True)
    updates = config['start_updates']
    initial_params = jax.device_get(agent.state.params)
    initial_state_hash = digest(agent.state)
    last_publish = 0.
    compute_seconds = 0.
    update_times = []
    first_delta = None
    def publish():
        nonlocal last_publish
        state_hash = digest(agent.state.params)
        server.publish_network({'params':jax.device_get(agent.state.params),'version':updates,'sha256':state_hash})
        record(root/'networks_sent.jsonl',dict(version=updates,sha256=state_hash,wall_time=time.time()))
        last_publish = time.monotonic()
    def sample():
        return concat_batches(online.sample(config['batch_size']//2,pack_obs_and_next_obs=True),
                              demo.sample(config['batch_size']//2,pack_obs_and_next_obs=True),axis=0)
    try:
        write_json(root/'learner_ready.json',dict(devices=[str(d) for d in jax.devices()],
                   restored=restore_info,initial_state_sha256=initial_state_hash,
                   initial_optimizer_step=int(agent.state.step),demo_slots=len(demo),online_slots=len(online)))
        while True:
            with lock:
                status = dict(progress)
            if time.monotonic()-status['heartbeat']>config['timeout']:
                raise TimeoutError('Actor heartbeat deadline')
            count = server.last_update_id_map['actor_env']+1
            permitted = quota(count,config)
            if status['ready'] and (time.monotonic()-last_publish>2 and updates==config['start_updates']):
                publish()
            if updates < permitted:
                tick = time.monotonic()
                for _ in range(config['cta_ratio']-1):
                    agent,info = agent.update(sample(),networks_to_update=frozenset({'critic'}))
                agent,info = agent.update(sample(),networks_to_update=frozenset({'critic','actor','temperature'}))
                jax.block_until_ready(agent)
                if not all(np.isfinite(np.asarray(v)).all() for v in jax.tree_util.tree_leaves(info)):
                    raise FloatingPointError('Nonfinite learner metric')
                compute_seconds += time.monotonic()-tick
                updates += 1
                now = time.time()
                update_times.append(now)
                if first_delta is None:
                    first_delta = parameter_delta(initial_params,agent.state.params)
                record(root/'updates.jsonl',dict(update=updates,state_step=int(agent.state.step),
                       acknowledged_transitions=count,wall_time=now,compute_seconds=time.monotonic()-tick,
                       metrics=jax.tree_util.tree_map(lambda x:np.asarray(x).tolist(),info)))
                if updates % config['publish_period']==0:
                    publish()
                continue
            barrier = status['barrier']
            if barrier and barrier['actor_steps']>status['committed_steps']:
                if (count!=barrier['actor_steps'] or
                    server.last_update_id_map['actor_env_intvn']+1!=barrier['corrections']):
                    raise ValueError('Barrier data cursors are not acknowledged')
                part=barrier['part']
                if sha256(part['path'])!=part['sha256']:
                    raise ValueError('Actor replay chunk changed')
                parts.append(part)
                metadata = dict(kind='sim-sac',config=config,updates=updates,
                                replay_rng=[b.np_random.bit_generator.state for b in buffers])
                checkpoint = checkpoint_at_barrier(root/'checkpoints',agent.state,metadata)
                restored,_ = restore_snapshot(checkpoint,agent.state)
                if not tree_equal(restored,agent.state):
                    raise AssertionError('Full learner checkpoint restore differs')
                commit = dict(config=config,checkpoint=str(checkpoint),state_sha256=sha256(checkpoint/'state.msgpack'),
                              state_tree_sha256=digest(agent.state),updates=updates,
                              state_step=int(agent.state.step),parts=parts,
                              replay_rng=metadata['replay_rng'],**{k:v for k,v in barrier.items() if k!='part'})
                write_json(root/'commit.json',commit)
                with lock:
                    progress['committed_steps'] = count
                publish()
                record(root/'commits.jsonl',dict(actor_steps=count,updates=updates,checkpoint=str(checkpoint),wall_time=time.time()))
            if status['done']:
                if status['committed_steps']!=count:
                    raise ValueError('Actor ended without a committed tail')
                break
            time.sleep(.01)
        summary = dict(status='passed',updates=updates-config['start_updates'],total_updates=updates,
                       state_step=int(agent.state.step),online_slots=len(online),demo_slots=len(demo),
                       prefilled_transitions=prefilled_transitions,
                       acknowledged_transitions=count,acknowledged_corrections=server.last_update_id_map['actor_env_intvn']+1,
                       seconds=time.monotonic()-start,active_compute_seconds=compute_seconds,
                       update_coverage_seconds=update_times[-1]-update_times[0] if len(update_times)>1 else 0.,
                       first_update_parameter_delta=first_delta,
                       final_parameter_delta=parameter_delta(initial_params,agent.state.params),
                       restored_full_state=restore_info,checkpoint_roundtrip_equal=True)
        if config['intervention'] == 'keyboard':
            write_json(root/'keyboard_buffer_audit.json',
                       verify_keyboard_buffers(buffers, parts, config['start_actor_steps']))
        # Read-only audit samples from the actual received buffers, after the
        # committed training boundary. Their sampling RNG is not resumed.
        if len(online):
            with (root/'replay_samples.pkl').open('wb') as stream:
                pickle.dump({'online':online.sample(64),'demo':demo.sample(64)},stream)
        write_json(root/'learner_summary.json',summary)
    finally:
        close_trainer_server(server)
