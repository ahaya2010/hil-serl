"""Process-local model reuse across tasks; device ownership remains per session."""
from pathlib import Path

from .episodes import digest


class SessionModels:
    def __init__(self):
        self.policies = {}
        self.rewards = {}

    def acquire(self, args, task):
        from .policies import load_policy

        checkpoint = str(Path(args.checkpoint).resolve()) if args.checkpoint else None
        key = (digest(task), args.policy, checkpoint,
               getattr(args, 'policy_sampling', 'deterministic'),
               getattr(args, 'policy_seed', None),
               getattr(args, 'allow_experimental_policy', False))
        if key not in self.policies:
            policy = load_policy(args.policy, args.checkpoint, task, key[3], key[4],
                                 allow_experimental=key[5])
            policy.warmup()
            self.policies[key] = policy
            print(f"跨回合模型已准备：{policy.info['kind']}；本进程后续复用。", flush=True)
        policy = self.policies[key]
        policy.begin_episode()
        reward = None
        acceptance = getattr(args, 'reward_acceptance', None)
        if acceptance:
            from .reward_inference import load_acceptance, VisualInsertionModel

            reward_key = (digest(task), str(Path(acceptance).resolve()))
            if reward_key not in self.rewards:
                accepted = load_acceptance(acceptance, task)
                self.rewards[reward_key] = VisualInsertionModel(accepted['checkpoint'], task)
            reward = self.rewards[reward_key]  # Stateless frame classifier.
        return policy, reward


class ReusableRecorder:
    """Retain only models, never robot/camera workers or session control state."""
    def __init__(self):
        self.models = SessionModels()
        self.capture = None

    def __call__(self, args, config):
        from .session import record

        if getattr(args, 'persistent_capture', False) and self.capture is None:
            from .persistent_capture import PersistentCapture
            from datetime import datetime
            root = Path(args.output).parent / 'collections' / datetime.now().strftime('runtime-%Y%m%d-%H%M%S-%f')
            self.capture = PersistentCapture(root)
        return record(args, config, model_cache=self.models, persistent=self.capture)

    def close(self):
        if self.capture is not None:
            self.capture.close()
