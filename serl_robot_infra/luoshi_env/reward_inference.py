"""Frozen insertion classifier with explicit selected camera inputs."""
import json
from pathlib import Path
import time

import numpy as np

from .episodes import digest, file_hash


def classifier_image_keys(contract, requested=None):
    """Select model inputs while preserving the full recording contract."""
    from .model_cameras import select_image_keys
    return select_image_keys(contract, requested)


def load_acceptance(path, task=None, *, allow_unvalidated=False):
    result = json.loads(Path(path).read_text())
    if (result.get('schema') != 'luoshi-visual-reward-acceptance-v1'
            or result.get('status') not in (('passed', 'operator_accepted', 'not_ready') if allow_unvalidated else ('passed', 'operator_accepted')) or result.get('task') != 'insertion_only'
            or result.get('comparison') != '>' or result.get('threshold') != .85):
        raise ValueError('Visual reward has not passed insertion-only acceptance at p > 0.85')
    if result['status'] == 'operator_accepted':
        decision = result.get('operator_decision', {})
        source = Path(decision.get('validation_path', ''))
        if (decision.get('use_visual_rewards') is not True or not decision.get('reason')
                or not source.is_file() or file_hash(source) != decision.get('validation_sha256')):
            raise ValueError('Operator acceptance requires an explicit, pinned decision')
        original = json.loads(source.read_text())
        for key in ('checkpoint_sha256', 'metadata_sha256', 'dataset_sha256', 'contract_sha256', 'episodes'):
            if original.get(key) != result.get(key):
                raise ValueError('Operator acceptance changed original validation evidence')
    checkpoint = Path(result['checkpoint'])
    if (file_hash(checkpoint/'state.msgpack') != result['checkpoint_sha256']
            or file_hash(checkpoint/'metadata.json') != result['metadata_sha256']):
        raise ValueError('Accepted classifier changed')
    if file_hash(result['dataset_path']) != result['dataset_sha256']:
        raise ValueError('Accepted classifier dataset changed')
    if task is not None and digest(task) != result['contract_sha256']:
        raise ValueError('Accepted classifier robot/camera contract differs')
    return result


class VisualInsertionModel:
    def __init__(self, checkpoint, task=None):
        from serl_launcher.utils.tensorflow_utils import configure_tensorflow_cpu
        configure_tensorflow_cpu()
        import jax
        from serl_launcher.networks.reward_classifier import create_classifier
        from serl_launcher.utils.offline_training import restore_snapshot
        checkpoint = Path(checkpoint)
        meta = json.loads((checkpoint/'metadata.json').read_text())
        if meta.get('classifier_input', {}).get('offline_only') or meta.get('classifier_input', {}).get('size',128) != 128:
            raise ValueError('Offline resolution experiment requires raw RGB preprocessing; not supported by live 128 inputs')
        if meta.get('kind') != 'visual-inserted-classifier' or meta.get('task') != 'insertion_only':
            raise ValueError('Not an insertion-state classifier checkpoint')
        self.task = meta['contract']
        if task is not None and task != self.task:
            raise ValueError('Classifier input contract differs from recording')
        self.keys = classifier_image_keys(self.task, meta['image_keys'])
        sample = {k:np.zeros((1,128,128,3), np.uint8) for k in self.keys}
        template = create_classifier(jax.random.PRNGKey(meta['seed']), sample, list(self.keys))
        state, _ = restore_snapshot(checkpoint, template)
        self._infer = jax.jit(lambda obs:jax.nn.sigmoid(
            state.apply_fn({'params':state.params}, obs, train=False)).reshape(-1))
        self.info = dict(checkpoint=str(checkpoint.resolve()), checkpoint_sha256=meta['state_sha256'],
                         contract_sha256=digest(self.task), threshold=.85, comparison='>')
        started = time.monotonic()
        self.probability(sample)
        self.warmup_ms = (time.monotonic()-started)*1000

    def probabilities(self, observations):
        images = {}
        for key in self.keys:
            image = np.asarray(observations[key])
            if image.ndim != 5 or image.shape[1:] != (1,128,128,3) or image.dtype != np.uint8:
                raise ValueError('Classifier requires batches of RGB uint8 (1,128,128,3)')
            images[key] = image
        result = np.asarray(self._infer(images))
        if not np.isfinite(result).all() or np.any((result < 0) | (result > 1)):
            raise ValueError('Invalid classifier output')
        return result

    def probability(self, observation):
        return float(self.probabilities({k:np.asarray(observation[k])[None] for k in self.keys})[0])


def sequence_metrics(probabilities, positive):
    """First-hit termination evaluated on an entire held-out observation stream."""
    probabilities = np.asarray(probabilities)
    positive = np.asarray(positive, dtype=bool)
    if probabilities.shape != positive.shape or not probabilities.size or not np.isfinite(probabilities).all():
        raise ValueError('Invalid classifier validation sequence')
    hits = np.flatnonzero(probabilities > .85)
    first = int(hits[0]) if len(hits) else None
    return dict(first_trigger=first, positive_episode=bool(positive.any()),
                correct_first_trigger=bool(first is not None and positive[first]),
                false_first_trigger=bool(first is not None and not positive[first]),
                false_positive_frames=int(((probabilities > .85) & ~positive).sum()),
                positive_frames=int(positive.sum()), negative_frames=int((~positive).sum()))
