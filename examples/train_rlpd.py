#!/usr/bin/env python3

import glob
import time
from serl_launcher.utils.tensorflow_utils import configure_tensorflow_cpu

configure_tensorflow_cpu()

import jax
import jax.numpy as jnp
import numpy as np
import tqdm
from absl import app, flags
from flax.training import checkpoints
import os
import copy
import pickle as pkl
import threading
from gymnasium.wrappers.record_episode_statistics import RecordEpisodeStatistics
from natsort import natsorted

from serl_launcher.agents.continuous.sac import SACAgent
from serl_launcher.agents.continuous.sac_hybrid_single import SACAgentHybridSingleArm
from serl_launcher.agents.continuous.sac_hybrid_dual import SACAgentHybridDualArm
from serl_launcher.utils.timer_utils import Timer
from serl_launcher.utils.train_utils import concat_batches

from agentlace.trainer import TrainerServer, TrainerClient
from agentlace.data.data_store import QueuedDataStore

from serl_launcher.utils.launcher import (
    make_sac_pixel_agent,
    make_sac_pixel_agent_hybrid_single_arm,
    make_sac_pixel_agent_hybrid_dual_arm,
    make_trainer_config,
    make_wandb_logger,
)
from serl_launcher.data.data_store import MemoryEfficientReplayBufferDataStore
from serl_launcher.utils.stage_runtime import (
    last_buffer_step as legacy_last_buffer_step, save_summary, confirmed_update,
    flush_transitions as legacy_flush_transitions,
    close_trainer_client, close_trainer_server,
)

from experiments.mappings import CONFIG_MAPPING

FLAGS = flags.FLAGS


def last_buffer_step(path):
    if getattr(config, 'durable_buffer_commits', False):
        from luoshi_env.replay import last_committed_step
        return last_committed_step(os.path.dirname(path))
    return legacy_last_buffer_step(path)


def flush_transitions(directory, pending, interrupted=False):
    if getattr(config, 'durable_buffer_commits', False):
        from luoshi_env.training import commit_pending
        return commit_pending(directory, pending, interrupted=interrupted)
    return legacy_flush_transitions(directory, pending, interrupted=interrupted)

flags.DEFINE_string("exp_name", None, "Name of experiment corresponding to folder.")
flags.DEFINE_integer("seed", 42, "Random seed.")
flags.DEFINE_boolean("learner", False, "Whether this is a learner.")
flags.DEFINE_boolean("actor", False, "Whether this is an actor.")
flags.DEFINE_string("ip", "localhost", "IP address of the learner.")
flags.DEFINE_multi_string("demo_path", None, "Path to the demo data.")
flags.DEFINE_string("checkpoint_path", None, "Path to save checkpoints.")
flags.DEFINE_integer("eval_checkpoint_step", 0, "Step to evaluate the checkpoint.")
flags.DEFINE_integer("eval_n_trajs", 0, "Number of trajectories to evaluate.")
flags.DEFINE_boolean("save_video", False, "Save video.")
flags.DEFINE_integer("max_steps", None, "Override actor steps or learner update count.")
flags.DEFINE_integer("trainer_port", 5588, "Agentlace request port.")
flags.DEFINE_integer("broadcast_port", 5589, "Agentlace parameter broadcast port.")
flags.DEFINE_integer("completion_timeout", 180, "Seconds to wait for actor readiness/completion.")
flags.DEFINE_string("sim_run_config", None, "Explicit local MuJoCo online lifecycle configuration.")

flags.DEFINE_boolean(
    "debug", False, "Debug mode."
)  # debug mode will disable wandb logging


devices = jax.local_devices()
num_devices = len(devices)
sharding = jax.sharding.PositionalSharding(devices)


def print_green(x):
    return print("\033[92m {}\033[00m".format(x))


##############################################################################


def actor(agent, data_store, intvn_data_store, env, sampling_rng):
    client = None
    pending = {"online": [], "demo": [], "step": -1}
    try:
        # Compile before resetting/arming the environment's command watchdog.
        # Warm the same RNG sharding and split used by the real actor loop;
        # a default uncommitted PRNGKey can otherwise trigger a second JIT.
        sampling_rng, warmup_key = jax.random.split(sampling_rng)
        warmup_obs = env.observation_space.sample()
        if getattr(env.unwrapped, 'episode_atomic_io', False):
            # Gym spaces sample OrderedDict; the live adapter returns dict.
            # They are different JAX pytrees despite identical shapes/dtypes.
            warmup_obs = dict(warmup_obs)
        for _ in range(3):
            # Warm the complete GPU-to-host path, including the first transfer.
            # The environment watchdog must start only after all startup work.
            np.asarray(jax.device_get(agent.sample_actions(
                observations=jax.device_put(warmup_obs),
                seed=warmup_key, argmax=False)))
        if not FLAGS.eval_checkpoint_step:
            if getattr(config, 'durable_buffer_commits', False):
                from luoshi_env.training import restore_stores
                restore_stores(FLAGS.checkpoint_path, data_store, intvn_data_store)
            else:
                offset = last_buffer_step(os.path.join(FLAGS.checkpoint_path, "buffer"))
                data_store.latest_seq_id = offset
                intvn_data_store.latest_seq_id = offset
            client = TrainerClient(
                "actor_env", FLAGS.ip,
                make_trainer_config(FLAGS.trainer_port, FLAGS.broadcast_port),
                data_stores={"actor_env": data_store, "actor_env_intvn": intvn_data_store},
                wait_for_server=True, timeout_ms=1000,
            )
            if (getattr(config, 'durable_buffer_commits', False)
                    and not confirmed_update(client)):
                raise RuntimeError('Cannot confirm committed replay restoration before starting actor')
        return _actor(agent, data_store, intvn_data_store, env, sampling_rng, client, pending)
    except RuntimeError as error:
        if getattr(env.unwrapped, 'episode_atomic_io', False):
            from usb_insertion.hil_env import OperatorExit
            if isinstance(error, OperatorExit):
                print_green(str(error))
                return
        raise
    finally:
        try:
            env.close()
        finally:
            try:
                flush_transitions(FLAGS.checkpoint_path, pending, interrupted=True)
            finally:
                if client is not None:
                    close_trainer_client(client)


def _actor(agent, data_store, intvn_data_store, env, sampling_rng, client, pending):
    """
    This is the actor loop, which runs when "--actor" is set to True.
    """
    if FLAGS.eval_checkpoint_step:
        success_counter = 0
        time_list = []

        ckpt = checkpoints.restore_checkpoint(
            os.path.abspath(FLAGS.checkpoint_path),
            agent.state,
            step=FLAGS.eval_checkpoint_step,
        )
        agent = agent.replace(state=ckpt)

        for episode in range(FLAGS.eval_n_trajs):
            obs, _ = env.reset()
            done = False
            start_time = time.time()
            while not done:
                sampling_rng, key = jax.random.split(sampling_rng)
                actions = agent.sample_actions(
                    observations=jax.device_put(obs),
                    argmax=False,
                    seed=key
                )
                actions = np.asarray(jax.device_get(actions))

                next_obs, reward, done, truncated, info = env.step(actions)
                done = done or truncated
                obs = next_obs

                if done:
                    if reward:
                        dt = time.time() - start_time
                        time_list.append(dt)
                        print(dt)

                    success_counter += reward
                    print(reward)
                    print(f"{success_counter}/{episode + 1}")

        print(f"success rate: {success_counter / FLAGS.eval_n_trajs}")
        print(f"average time: {np.mean(time_list)}")
        return  # after done eval, return and exit
    
    start_step = last_buffer_step(os.path.join(FLAGS.checkpoint_path, "buffer")) + 1
    if start_step >= config.max_steps:
        raise ValueError("--max_steps must exceed the saved actor step count")
    received_networks = 0
    episode_atomic_io = getattr(env.unwrapped, 'episode_atomic_io', False)
    pending_params = None
    params_lock = threading.Lock()

    # Function to update the agent with new params
    def update_params(params):
        nonlocal agent, received_networks, pending_params
        if episode_atomic_io:
            # Device transfers/parameter swaps wait until the physical episode stops.
            with params_lock:
                pending_params = params
            return
        agent = agent.replace(state=agent.state.replace(params=jax.device_put(params, sharding.replicate())))
        received_networks += 1
        if hasattr(env.unwrapped, "policy_version"):
            env.unwrapped.policy_version = received_networks

    client.recv_network_callback(update_params)

    def apply_pending_params():
        nonlocal agent, pending_params, received_networks
        with params_lock:
            params, pending_params = pending_params, None
        if params is not None:
            agent = agent.replace(state=agent.state.replace(
                params=jax.device_put(params, sharding.replicate())))
            # New parameter containers can change a JIT cache key; finish any
            # recompilation before the environment starts its command watchdog.
            _, key = jax.random.split(sampling_rng)
            warmup_obs = dict(env.observation_space.sample())
            for _ in range(3):
                np.asarray(jax.device_get(agent.sample_actions(
                    observations=jax.device_put(warmup_obs), seed=key, argmax=False)))
            received_networks += 1
            env.unwrapped.policy_version = received_networks
            print_green(f'Applied policy update {received_networks} for the next episode')

    if episode_atomic_io:
        env.unwrapped.before_start = apply_pending_params

    transitions = pending["online"]
    demo_transitions = pending["demo"]

    # training loop
    timer = Timer()
    running_return = 0.0
    already_intervened = False
    intervention_count = 0
    intervention_steps = 0

    pbar = tqdm.tqdm(range(start_step, config.max_steps), dynamic_ncols=True)
    # tqdm/Timer initialization is outside the first physical observation window.
    obs, _ = env.reset()
    done = False
    for step in pbar:
        timer.tick("total")

        with timer.context("sample_actions"):
            if step < config.random_steps:
                actions = env.action_space.sample()
            else:
                sampling_rng, key = jax.random.split(sampling_rng)
                actions = agent.sample_actions(
                    observations=jax.device_put(obs),
                    seed=key,
                    argmax=False,
                )
                actions = np.asarray(jax.device_get(actions))

        # Step environment
        with timer.context("step_env"):

            next_obs, reward, done, truncated, info = env.step(actions)
            if "left" in info:
                info.pop("left")
            if "right" in info:
                info.pop("right")

            # override the action with the intervention action
            if "intervene_action" in info:
                actions = info.pop("intervene_action")
                intervention_steps += 1
                if not already_intervened:
                    intervention_count += 1
                already_intervened = True
            else:
                already_intervened = False
            if "executed_action" in info:
                actions = info.pop("executed_action")

            running_return += reward
            transition = dict(
                observations=obs,
                actions=actions,
                next_observations=next_obs,
                rewards=reward,
                masks=1.0 - done,
                dones=done or truncated,
            )
            if episode_atomic_io:
                transition['infos'] = {key: info[key] for key in
                    ('episode_id', 'step', 'schema', 'action_source', 'arm_sources',
                     'control_epoch', 'takeover_id', 'contract_sha256', 'source_domain',
                     'policy_version', 'succeed', 'assisted', 'timeout')
                    if key in info}
            if 'grasp_penalty' in info:
                transition['grasp_penalty']= info['grasp_penalty']
            if getattr(config, 'durable_buffer_commits', False):
                from luoshi_env.training import enqueue_transition
                enqueue_transition(pending, transition, step, data_store, intvn_data_store)
            else:
                data_store.insert(transition)
                transitions.append(copy.deepcopy(transition))
                pending["step"] = step
                if already_intervened:
                    # Corrections can be nonadjacent: preserve each transition's own frames.
                    demo_transition = dict(transition, dones=True)
                    intvn_data_store.insert(demo_transition)
                    demo_transitions.append(copy.deepcopy(demo_transition))

            obs = next_obs
            if done or truncated:
                info["episode"]["intervention_count"] = intervention_count
                info["episode"]["intervention_steps"] = intervention_steps
                stats = {"environment": info}  # send stats to the learner to log
                client.request("send-stats", stats)
                pbar.set_description(f"last return: {running_return}")
                running_return = 0.0
                intervention_count = 0
                intervention_steps = 0
                already_intervened = False
                if episode_atomic_io:
                    flush_transitions(FLAGS.checkpoint_path, pending)
                if not confirmed_update(client):
                    raise RuntimeError("Learner unavailable; stopping actor instead of continuing motion")
                if step + 1 < config.max_steps:
                    obs, _ = env.reset()

        if step > 0 and config.buffer_period > 0 and step % config.buffer_period == 0:
            flush_transitions(FLAGS.checkpoint_path, pending)

        timer.tock("total")

        if step % config.log_period == 0 and not episode_atomic_io:
            stats = {"timer": timer.get_average_times()}
            client.request("send-stats", stats)

    if episode_atomic_io:
        env.close()  # A step budget can end mid-episode; stop before network/disk I/O.
    flush_transitions(FLAGS.checkpoint_path, pending, interrupted=True)
    if not confirmed_update(client):
        raise RuntimeError("Final actor upload was not acknowledged")
    summary = dict(steps=config.max_steps - start_step, received_networks=received_networks,
                   online_last_id=data_store.latest_data_id(),
                   intervention_last_id=intvn_data_store.latest_data_id())
    save_summary(FLAGS.checkpoint_path, "actor", summary)
    client.request("send-stats", {"actor_done": summary})


##############################################################################


def learner(rng, agent, replay_buffer, demo_buffer, wandb_logger=None):
    """
    The learner loop, which runs when "--learner" is set to True.
    """
    latest = checkpoints.latest_checkpoint(os.path.abspath(FLAGS.checkpoint_path))
    start_step = int(os.path.basename(latest)[11:]) + 1 if latest else 0
    if start_step >= config.max_steps:
        raise ValueError("--max_steps must exceed the saved learner update count")
    progress = {"step": start_step}
    actor_done = threading.Event()

    if getattr(config, 'precompile_learner', False):
        # Compile against the actual mixed-batch pytree before opening the server.
        # This keeps first-update autotuning out of a live robot episode when
        # actor and learner share a GPU. Discard probe updates/optimizer changes.
        warm_iterator = demo_buffer.get_iterator(sample_args={
            'batch_size': config.batch_size // 2, 'pack_obs_and_next_obs': True},
            device=sharding.replicate())
        warm_batch = concat_batches(next(warm_iterator), next(warm_iterator), axis=0)
        probe = agent
        for _ in range(2):
            probe, metrics = probe.update(warm_batch, networks_to_update=frozenset({'critic'}))
            jax.block_until_ready(metrics)
            probe, metrics = probe.update(warm_batch,
                networks_to_update=frozenset({'critic', 'actor', 'temperature'}))
            jax.block_until_ready(metrics)
        del probe, warm_batch, warm_iterator
        print_green('Learner JIT ready; original parameters and optimizers retained')

    def stats_callback(type: str, payload: dict) -> dict:
        """Callback for when server receives stats request."""
        assert type == "send-stats", f"Invalid request type: {type}"
        if "actor_done" in payload:
            actor_done.set()
        if wandb_logger is not None:
            wandb_logger.log(payload, step=progress["step"])
        return {}  # not expecting a response

    # Create server
    server = TrainerServer(
        make_trainer_config(FLAGS.trainer_port, FLAGS.broadcast_port),
        request_callback=stats_callback,
    )
    server.register_data_store("actor_env", replay_buffer)
    server.register_data_store("actor_env_intvn", demo_buffer)
    if getattr(config, 'durable_buffer_commits', False):
        # These IDs describe the exact snapshot restored into both stores;
        # retained actor queues must not upload already-restored rows again.
        server.last_update_id_map.update(config.restored_update_ids)
    server.start(threaded=True)
    try:
        _learner_updates(rng, agent, replay_buffer, demo_buffer, wandb_logger,
                         server, start_step, progress, actor_done)
    finally:
        close_trainer_server(server)


def _learner_updates(rng, agent, replay_buffer, demo_buffer, wandb_logger,
                     server, start_step, progress, actor_done):

    # Loop to wait until replay_buffer is filled
    pbar = tqdm.tqdm(
        total=config.training_starts,
        initial=len(replay_buffer),
        desc="Filling up replay buffer",
        position=0,
        leave=True,
    )
    deadline = time.monotonic() + FLAGS.completion_timeout
    while len(replay_buffer) < config.training_starts:
        if time.monotonic() > deadline:
            raise TimeoutError("Timed out waiting for actor transitions")
        pbar.update(len(replay_buffer) - pbar.n)  # Update progress bar
        time.sleep(1)
    pbar.update(len(replay_buffer) - pbar.n)  # Update progress bar
    pbar.close()

    # send the initial network to the actor
    server.publish_network(agent.state.params)
    print_green("sent initial network to actor")

    # 50/50 sampling from RLPD, half from demo and half from online experience
    replay_iterator = replay_buffer.get_iterator(
        sample_args={
            "batch_size": config.batch_size // 2,
            "pack_obs_and_next_obs": True,
        },
        device=sharding.replicate(),
    )
    demo_iterator = demo_buffer.get_iterator(
        sample_args={
            "batch_size": config.batch_size // 2,
            "pack_obs_and_next_obs": True,
        },
        device=sharding.replicate(),
    )

    # wait till the replay buffer is filled with enough data
    timer = Timer()
    
    if isinstance(agent, SACAgent):
        train_critic_networks_to_update = frozenset({"critic"})
        train_networks_to_update = frozenset({"critic", "actor", "temperature"})
    else:
        train_critic_networks_to_update = frozenset({"critic", "grasp_critic"})
        train_networks_to_update = frozenset({"critic", "grasp_critic", "actor", "temperature"})

    for step in tqdm.tqdm(
        range(start_step, config.max_steps), dynamic_ncols=True, desc="learner"
    ):
        progress["step"] = step
        # run n-1 critic updates and 1 critic + actor update.
        # This makes training on GPU faster by reducing the large batch transfer time from CPU to GPU
        for critic_step in range(config.cta_ratio - 1):
            with timer.context("sample_replay_buffer"):
                batch = next(replay_iterator)
                demo_batch = next(demo_iterator)
                batch = concat_batches(batch, demo_batch, axis=0)

            with timer.context("train_critics"):
                agent, critics_info = agent.update(
                    batch,
                    networks_to_update=train_critic_networks_to_update,
                )

        with timer.context("train"):
            batch = next(replay_iterator)
            demo_batch = next(demo_iterator)
            batch = concat_batches(batch, demo_batch, axis=0)
            agent, update_info = agent.update(
                batch,
                networks_to_update=train_networks_to_update,
            )
        # publish the updated network
        if step > 0 and step % (config.steps_per_update) == 0:
            agent = jax.block_until_ready(agent)
            server.publish_network(agent.state.params)

        if step % config.log_period == 0 and wandb_logger:
            wandb_logger.log(update_info, step=step)
            wandb_logger.log({"timer": timer.get_average_times()}, step=step)

        if (
            step > 0
            and config.checkpoint_period
            and step % config.checkpoint_period == 0
        ):
            checkpoints.save_checkpoint(
                os.path.abspath(FLAGS.checkpoint_path), agent.state, step=step, keep=100
            )

    if not all(np.isfinite(np.asarray(value)).all()
               for value in jax.tree_util.tree_leaves(update_info)):
        raise FloatingPointError("Nonfinite final learner metrics")
    checkpoints.save_checkpoint(os.path.abspath(FLAGS.checkpoint_path), agent.state,
                                step=config.max_steps - 1, keep=100, overwrite=True)
    server.publish_network(agent.state.params)
    if getattr(config, "wait_for_actor", False):
        if not actor_done.wait(FLAGS.completion_timeout):
            raise TimeoutError("Actor did not finish before completion deadline")
    save_summary(FLAGS.checkpoint_path, "learner", dict(
        updates=config.max_steps - start_step, online_slots=len(replay_buffer),
        demo_slots=len(demo_buffer), last_update_ids=server.last_update_id_map,
        metrics=jax.tree_util.tree_map(lambda value: np.asarray(value).tolist(), update_info),
        checkpoint_step=config.max_steps - 1))


##############################################################################


def main(_):
    global config
    if FLAGS.actor == FLAGS.learner:
        raise ValueError("Select exactly one of --actor or --learner")
    if FLAGS.exp_name not in CONFIG_MAPPING:
        raise ValueError(f"Unknown experiment: {FLAGS.exp_name}")
    if not FLAGS.checkpoint_path:
        raise ValueError("--checkpoint_path is required")
    config = CONFIG_MAPPING[FLAGS.exp_name]()
    if FLAGS.sim_run_config:
        if FLAGS.exp_name not in ('nubelax_sim', 'usb_dual_online'):
            raise ValueError('Unsupported online simulation experiment')
        from serl_launcher.utils.sim_online import run
        return run('actor' if FLAGS.actor else 'learner', FLAGS.sim_run_config, config)
    if FLAGS.max_steps is not None:
        if FLAGS.max_steps < 1:
            raise ValueError("--max_steps must be positive")
        config.max_steps = FLAGS.max_steps
    if FLAGS.learner and (not FLAGS.demo_path or any(not os.path.isfile(p) for p in FLAGS.demo_path)):
        raise ValueError("Learner requires existing --demo_path files")

    assert config.batch_size % num_devices == 0
    # seed
    rng = jax.random.PRNGKey(FLAGS.seed)
    rng, sampling_rng = jax.random.split(rng)

    assert FLAGS.exp_name in CONFIG_MAPPING, "Experiment folder not found."
    env = config.get_environment(
        fake_env=FLAGS.learner,
        save_video=FLAGS.save_video,
        classifier=True,
    )
    env = RecordEpisodeStatistics(env)

    rng, sampling_rng = jax.random.split(rng)
    
    if config.setup_mode == 'single-arm-fixed-gripper' or config.setup_mode == 'dual-arm-fixed-gripper':   
        agent: SACAgent = make_sac_pixel_agent(
            seed=FLAGS.seed,
            sample_obs=env.observation_space.sample(),
            sample_action=env.action_space.sample(),
            image_keys=config.image_keys,
            encoder_type=config.encoder_type,
            discount=config.discount,
        )
        include_grasp_penalty = False
    elif config.setup_mode == 'single-arm-learned-gripper':
        agent: SACAgentHybridSingleArm = make_sac_pixel_agent_hybrid_single_arm(
            seed=FLAGS.seed,
            sample_obs=env.observation_space.sample(),
            sample_action=env.action_space.sample(),
            image_keys=config.image_keys,
            encoder_type=config.encoder_type,
            discount=config.discount,
        )
        include_grasp_penalty = True
    elif config.setup_mode == 'dual-arm-learned-gripper':
        agent: SACAgentHybridDualArm = make_sac_pixel_agent_hybrid_dual_arm(
            seed=FLAGS.seed,
            sample_obs=env.observation_space.sample(),
            sample_action=env.action_space.sample(),
            image_keys=config.image_keys,
            encoder_type=config.encoder_type,
            discount=config.discount,
        )
        include_grasp_penalty = True
    else:
        raise NotImplementedError(f"Unknown setup mode: {config.setup_mode}")

    # replicate agent across devices
    # need the jnp.array to avoid a bug where device_put doesn't recognize primitives
    agent = jax.device_put(
        jax.tree_util.tree_map(jnp.array, agent), sharding.replicate()
    )

    latest = checkpoints.latest_checkpoint(os.path.abspath(FLAGS.checkpoint_path))
    if latest:
        ckpt = checkpoints.restore_checkpoint(
            os.path.abspath(FLAGS.checkpoint_path),
            agent.state,
        )
        agent = agent.replace(state=ckpt)
        ckpt_number = os.path.basename(
            checkpoints.latest_checkpoint(os.path.abspath(FLAGS.checkpoint_path))
        )[11:]
        print_green(f"Loaded previous checkpoint at step {ckpt_number}.")

    def create_replay_buffer_and_wandb_logger():
        replay_buffer = MemoryEfficientReplayBufferDataStore(
            env.observation_space,
            env.action_space,
            capacity=config.replay_buffer_capacity,
            image_keys=config.image_keys,
            include_grasp_penalty=include_grasp_penalty,
        )
        # set up wandb and logging
        wandb_logger = make_wandb_logger(
            project="hil-serl",
            description=FLAGS.exp_name,
            debug=FLAGS.debug,
        )
        return replay_buffer, wandb_logger

    if FLAGS.learner:
        sampling_rng = jax.device_put(sampling_rng, device=sharding.replicate())
        replay_buffer, wandb_logger = create_replay_buffer_and_wandb_logger()
        demo_buffer = MemoryEfficientReplayBufferDataStore(
            env.observation_space,
            env.action_space,
            capacity=config.replay_buffer_capacity,
            image_keys=config.image_keys,
            include_grasp_penalty=include_grasp_penalty,
        )

        assert FLAGS.demo_path is not None
        for path in FLAGS.demo_path:
            with open(path, "rb") as f:
                transitions = pkl.load(f)
                for transition in transitions:
                    if 'infos' in transition and 'grasp_penalty' in transition['infos']:
                        transition['grasp_penalty'] = transition['infos']['grasp_penalty']
                    demo_buffer.insert(transition)
        print_green(f"demo buffer size: {len(demo_buffer)}")
        if len(demo_buffer) == 0:
            raise ValueError("Demonstration files are empty")
        print_green(f"online buffer size: {len(replay_buffer)}")

        if FLAGS.checkpoint_path is not None and getattr(config, 'durable_buffer_commits', False):
            from luoshi_env.training import restore_stores
            config.restored_update_ids = restore_stores(FLAGS.checkpoint_path, replay_buffer, demo_buffer)

        if (not getattr(config, 'durable_buffer_commits', False)
                and FLAGS.checkpoint_path is not None and os.path.exists(
            os.path.join(FLAGS.checkpoint_path, "buffer")
        )):
            for file in natsorted(glob.glob(os.path.join(FLAGS.checkpoint_path, "buffer/*.pkl"))):
                with open(file, "rb") as f:
                    transitions = pkl.load(f)
                    for transition in transitions:
                        replay_buffer.insert(transition)
            print_green(
                f"Loaded previous buffer data. Replay buffer size: {len(replay_buffer)}"
            )

        if (not getattr(config, 'durable_buffer_commits', False)
                and FLAGS.checkpoint_path is not None and os.path.exists(
            os.path.join(FLAGS.checkpoint_path, "demo_buffer")
        )):
            for file in natsorted(glob.glob(
                os.path.join(FLAGS.checkpoint_path, "demo_buffer/*.pkl")
            )):
                with open(file, "rb") as f:
                    transitions = pkl.load(f)
                    for transition in transitions:
                        demo_buffer.insert(transition)
            print_green(
                f"Loaded previous demo buffer data. Demo buffer size: {len(demo_buffer)}"
            )

        # learner loop
        print_green("starting learner loop")
        learner(
            sampling_rng,
            agent,
            replay_buffer,
            demo_buffer=demo_buffer,
            wandb_logger=wandb_logger,
        )

    elif FLAGS.actor:
        sampling_rng = jax.device_put(sampling_rng, sharding.replicate())
        queue_type = QueuedDataStore
        if getattr(config, 'durable_buffer_commits', False):
            from luoshi_env.training import DurableQueuedDataStore
            queue_type = DurableQueuedDataStore
        data_store = queue_type(50000)  # the queue size on the actor
        intvn_data_store = queue_type(50000)

        # actor loop
        print_green("starting actor loop")
        actor(
            agent,
            data_store,
            intvn_data_store,
            env,
            sampling_rng,
        )

    else:
        raise NotImplementedError("Must be either a learner or an actor")


if __name__ == "__main__":
    app.run(main)
