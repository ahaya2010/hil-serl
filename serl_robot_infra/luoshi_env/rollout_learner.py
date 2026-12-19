"""Learner-backed models for the existing operator-paced rollout/reset loop."""
import json
from pathlib import Path

from .actor_learner import ActorClient, protocol
from .session_models import SessionModels, ReusableRecorder
from usb_insertion.recording import atomic_json


def prepare_learner_args(args):
    """Select the service's bootstrap checkpoint before any hardware is opened."""
    root = Path(args.learner_output).resolve()
    ready = json.loads((root / 'ready.json').read_text())
    if Path(ready['buffers']).resolve() != Path(args.buffers).resolve():
        raise ValueError('Rollout and Learner must use the same replay directory')
    # Manual y/f episodes need Learner-side visual relabeling, not the older
    # loader which requires per-frame classifier evidence from the Actor.
    watch = ready.get('watch_replay')
    if watch is None:
        watch = json.loads((root / 'training-config.json').read_text()).get('watch_replay', False)
    if not watch:
        raise ValueError('Manual rollout requires Learner --serve --watch-replay')
    args.learner_output = root
    args.checkpoint = Path(ready['checkpoint']).resolve()
    args.policy = 'checkpoint'
    args.learner_ready = ready


class LearnerModels(SessionModels):
    def __init__(self, args):
        super().__init__()
        self.ready = args.learner_ready
        self.output = (Path(args.output) / 'actor-sync' /
                       self.ready['identity']['model_sha256'])
        self.host = args.learner_host
        self.client = None

    def acquire(self, args, task):
        policy, reward = super().acquire(args, task)
        if getattr(args, 'purpose', 'task') == 'reset':
            return policy, reward
        identity = protocol(policy.metadata['model'], task,
                            self.ready['identity']['classifier_sha256'])
        if policy.info['kind'] != 'sac' or identity != self.ready['identity']:
            raise ValueError('Learner policy model/camera/action contract differs')
        if self.client is None:
            self.output.mkdir(parents=True, exist_ok=True)
            self.client = ActorClient(identity, self.output, host=self.host,
                                      port=self.ready['trainer_port'],
                                      broadcast_port=self.ready['broadcast_port'])
        # This runs before record() starts workers, never inside an RT callback.
        if not self.client.fetch():
            raise RuntimeError('Learner unavailable; next rollout not started')
        self.client.apply_pending(policy)
        if self.client.last_step < 0:
            raise RuntimeError('Learner has not supplied valid policy parameters')
        policy.begin_episode()
        print('本回合策略：Learner step={}，optimizer step={}，版本={}；回合内固定。'.format(
            policy.info.get('learner_step'), policy.info['step'],
            policy.info['version'][:12]), flush=True)
        print('数据传输：' + str(self.client.flush()), flush=True)
        print('Learner 入库核验：' + str(self.client.status()), flush=True)
        return policy, reward


class LearnerRecorder(ReusableRecorder):
    def __init__(self, args):
        super().__init__()
        self.models = LearnerModels(args)

    def __call__(self, args, config):
        code = super().__call__(args, config)
        if getattr(args, 'purpose', 'task') == 'task':
            report = json.loads((Path(args.output) / 'report.json').read_text())
            if (report['status'] == 'passed' and report['export_committed']
                    and report['outcome'] in ('success', 'failure')):
                client = self.models.client
                client.enqueue(args.buffers, Path(args.output).name)
                atomic_json(Path(args.output) / 'learner-transfer.json', client.flush())
        return code

    def close(self):
        try:
            super().close()
        finally:
            if self.models.client is not None:
                self.models.client.close()
