"""Agentlace transport for concurrent Luoshi collection and SAC learning.

The current deployment uses a shared replay filesystem. Only durable episode
commit descriptors cross the request channel; actor weights use the broadcast
channel. Camera frames are not duplicated into a second on-disk replay.
"""
import hashlib
import json
from pathlib import Path
from queue import Empty, Queue
import threading

from .episodes import digest, file_hash
from usb_insertion.recording import atomic_json


def trainer_config(port, broadcast_port):
    from agentlace.trainer import TrainerConfig
    return TrainerConfig(port_number=port, broadcast_port=broadcast_port,
                         request_types=['send-stats'], version='luoshi-insertion-async-v1')


def protocol(model, task, classifier_sha256):
    return dict(schema='luoshi-insertion-async-v1', model_sha256=digest(model),
                contract_sha256=digest(task), classifier_sha256=classifier_sha256)


class LearnerService:
    """Network callbacks enqueue work; IO validation runs off the training thread."""
    def __init__(self, output, identity, loader, port=5598, broadcast_port=5599, seen=()):
        self.output = Path(output)
        self.identity = identity
        self.loader = loader
        self.incoming = self.output/'incoming'
        self.incoming.mkdir(parents=True, exist_ok=True)
        self.jobs, self.ready = Queue(), Queue()
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.seen = set(seen)
        self.pending = set()
        self.latest = None
        self.server = None
        self.port, self.broadcast_port = port, broadcast_port

    def request(self, kind, payload):
        try:
            if kind != 'send-stats' or payload.get('identity') != self.identity:
                raise ValueError('Actor/Learner model, camera or reward version differs')
            operation = payload['operation']
            if operation == 'hello':
                return dict(success=True, identity=self.identity)
            if operation == 'parameters':
                with self.lock:
                    return dict(success=True, network=self.latest)
            if operation == 'status':
                results={}
                for eid in payload.get('episode_ids',[]):
                    if Path(eid).name != eid:
                        raise ValueError('Invalid episode ID')
                    path=self.incoming/(eid+'-result.json')
                    results[eid]=json.loads(path.read_text()) if path.exists() else dict(status='queued_or_unknown')
                return dict(success=True,episodes=results)
            if operation != 'commit':
                raise ValueError('Unsupported request')
            entry = payload['entry']
            eid = entry['episode_id']
            if not eid or Path(eid).name != eid or len(entry['commit_sha256']) != 64:
                raise ValueError('Invalid commit descriptor')
            with self.lock:
                path = self.incoming/(eid+'.json')
                if path.exists() and json.loads(path.read_text())['commit_sha256'] != entry['commit_sha256']:
                    raise ValueError('An episode ID was reused with different data')
                if eid in self.seen:
                    return dict(success=True, status='already_loaded')
                if eid not in self.pending:
                    atomic_json(path, entry)
                    self.pending.add(eid)
                    self.jobs.put(entry)
            return dict(success=True, status='durably_queued')
        except Exception as exc:
            return dict(success=False, error=str(exc))

    def _load(self):
        while not self.stop_event.is_set():
            try:
                entry = self.jobs.get(timeout=.2)
            except Empty:
                continue
            eid = entry['episode_id']
            try:
                loaded = self.loader(entry)
                self.ready.put((entry, loaded))
                atomic_json(self.incoming/(eid+'-result.json'), dict(status='validated', **entry))
            except Exception as exc:
                atomic_json(self.incoming/(eid+'-result.json'), dict(status='rejected', error=str(exc), **entry))

    def __enter__(self):
        from agentlace.trainer import TrainerServer
        self.server = TrainerServer(trainer_config(self.port,self.broadcast_port), request_callback=self.request)
        self.server.start(threaded=True)
        self.worker = threading.Thread(target=self._load, daemon=True)
        self.worker.start()
        return self

    def publish(self, actor_params, step, *, learner_step=None):
        import jax
        from flax import serialization
        raw = serialization.to_bytes(jax.device_get(actor_params))
        message = dict(identity=self.identity, step=int(step), params=raw,
                       sha256=hashlib.sha256(raw).hexdigest())
        if learner_step is not None:
            message['learner_step'] = int(learner_step)
        with self.lock:
            self.latest = message
        self.server.publish_network(message)
        with (self.output/'published-policies.jsonl').open('a') as log:
            log.write(json.dumps(dict(step=int(step), learner_step=learner_step,
                                      sha256=message['sha256'])) + '\n')

    def drain(self):
        loaded = []
        while True:
            try:
                entry, rows = self.ready.get_nowait()
            except Empty:
                break
            with self.lock:
                if entry['episode_id'] in self.seen:
                    continue
                self.seen.add(entry['episode_id'])
            loaded.append((entry, rows))
        return loaded

    def __exit__(self, *args):
        from serl_launcher.utils.stage_runtime import close_trainer_server
        self.stop_event.set()
        self.worker.join(timeout=5)
        close_trainer_server(self.server)


class ActorClient:
    """Latest-only weight mailbox; caller applies it only with devices stopped."""
    def __init__(self, identity, output, host='127.0.0.1', port=5598, broadcast_port=5599):
        from agentlace.trainer import TrainerClient
        self.identity = identity
        self.output = Path(output)
        self.outbox = self.output/'outbox'
        self.outbox.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.pending = None
        self.last_step = -1
        class RequestClient(TrainerClient):
            def update(self):
                return True  # This adapter sends durable commit requests, not array stores.
        self.client = RequestClient('luoshi_actor',host,trainer_config(port,broadcast_port),
                                    wait_for_server=False,timeout_ms=3000)
        response = self.client.request('send-stats',dict(identity=identity, operation='hello'))
        if not response or not response.get('success'):
            self.close()
            raise ValueError('Learner handshake failed: '+str(response))
        self.client.recv_network_callback(self._receive)

    def _receive(self, message):
        if (not isinstance(message,dict) or message.get('identity') != self.identity
                or type(message.get('step')) is not int or message['step'] < 0
                or not isinstance(message.get('params'),bytes)):
            return
        if hashlib.sha256(message['params']).hexdigest() != message.get('sha256'):
            return
        with self.lock:
            newest = self.pending['step'] if self.pending else self.last_step
            if message['step'] > newest:
                self.pending = message

    def fetch(self):
        """Recover a missed PUB message between episodes; never call in RT."""
        response = self.client.request('send-stats',dict(identity=self.identity,operation='parameters'))
        if response and response.get('success'):
            self._receive(response.get('network'))
            return True
        return False

    def apply_pending(self, policy):
        from flax import serialization
        import jax
        import numpy as np
        with self.lock:
            message, self.pending = self.pending, None
            if message is not None:
                self.last_step = message['step']
        if message is None:
            return False
        current = policy.agent.state.params
        actor = serialization.from_bytes(current['modules_actor'], message['params'])
        old_leaves = jax.tree_util.tree_leaves(current['modules_actor'])
        new_leaves = jax.tree_util.tree_leaves(actor)
        if (len(old_leaves) != len(new_leaves) or any(a.shape != b.shape or not np.isfinite(np.asarray(b)).all()
                                                    for a,b in zip(old_leaves,new_leaves))):
            raise ValueError('Broadcast actor parameter structure differs')
        from flax.core import freeze, unfreeze
        params = unfreeze(current)
        params['modules_actor'] = actor
        params = freeze(params) if type(current).__name__ == 'FrozenDict' else params
        policy.agent = policy.agent.replace(state=policy.agent.state.replace(params=jax.device_put(params)))
        policy.warmup_loaded()
        policy.info.update(version=message['sha256'],step=message['step'],
                           learner_step=message.get('learner_step'),
                           parameter_source='agentlace_learner',
                           bootstrap_checkpoint=policy.info.get('bootstrap_checkpoint',policy.info.get('checkpoint')),
                           checkpoint=None)
        self.last_step = message['step']
        atomic_json(self.output/'actor-policy.json',policy.info)
        return True

    def enqueue(self, buffers, eid):
        marker = Path(buffers)/'commits'/(eid+'.json')
        entry = dict(episode_id=eid, commit_sha256=file_hash(marker))
        atomic_json(self.outbox/(eid+'.json'),entry)

    def flush(self):
        """Durable retry after normal recording cleanup, not in the action loop."""
        for path in sorted(self.outbox.glob('*.json')):
            entry = json.loads(path.read_text())
            response = self.client.request('send-stats',dict(identity=self.identity,operation='commit',entry=entry))
            if not response or not response.get('success'):
                return dict(status='pending', response=response)
            # Receipt is retained; only the tiny retry descriptor is moved.
            destination = self.output/'receipts'
            destination.mkdir(exist_ok=True)
            path.replace(destination/path.name)
        return dict(status='sent')

    def status(self):
        ids=[p.stem for p in sorted((self.output/'receipts').glob('*.json'))[-10:]]
        return self.client.request('send-stats',dict(identity=self.identity,operation='status',episode_ids=ids))

    def close(self):
        from serl_launcher.utils.stage_runtime import close_trainer_client
        close_trainer_client(self.client)


def load_live_episode(buffers, entry, task, classifier_sha256, history_length, *, allow_synthetic=False, image_keys=None):
    """Verified terminal task rows, with causal history before intervention selection."""
    from .episodes import verify_episode_commit
    from .model_inputs import history_records
    from usb_insertion.recording import read_steps
    marker = Path(buffers)/'commits'/(entry['episode_id']+'.json')
    if file_hash(marker) != entry['commit_sha256']:
        raise ValueError('Incoming commit changed')
    commit = json.loads(marker.read_text())
    directory = Path(commit['episode_path'])
    session = json.loads((directory/'session.json').read_text())
    report = json.loads((directory.parent/'report.json').read_text())
    if (session.get('purpose') == 'reset' or session.get('task_objective') != 'insertion_only'
            or session['backend'] not in (('live','synthetic') if allow_synthetic else ('live',)) or session['mode'] != 'online'
            or session['contract'] != task or report['status'] != 'passed'
            or session.get('visual_reward',{}).get('checkpoint_sha256') != classifier_sha256):
        raise ValueError('Incoming episode is not this validated live insertion task')
    if commit['final']['outcome'] not in ('success','failure'):
        raise ValueError('Incomplete online task excluded')
    if (commit['final']['outcome'] == 'success'
            and commit['final']['reason'] != 'visual_insertion_probability_gt_0.85'):
        raise ValueError('Success was not produced by the validated classifier')
    _, data = verify_episode_commit(directory,buffers,allow_diagnostic=allow_synthetic)
    probabilities = []
    for _, meta in read_steps(directory,array_keys=()):
        visual = meta.get('visual_reward')
        if (meta['command'].get('retreat') or not visual
                or visual['checkpoint_sha256'] != classifier_sha256):
            raise ValueError('Missing visual evidence or reset motion inside task')
        probabilities.append(visual['next_observation_probability'])
    from .visual_reward import insertion_reward_trace
    trace = insertion_reward_trace(probabilities)
    if ((trace is not None) != (commit['final']['outcome']=='success')
            or (trace and trace['stop_exclusive'] != len(data['buffer']))):
        raise ValueError('Visual terminal evidence differs from committed rewards')
    if file_hash(marker) != entry['commit_sha256']:
        raise ValueError('Incoming commit changed during validation')
    from .model_cameras import select_image_keys
    from .model_inputs import actionable_records
    return actionable_records(history_records(data['buffer'],history_length,select_image_keys(task, image_keys)))
