"""Read-only image occlusion diagnostics; no gradients or model updates."""
import cv2
import jax
import numpy as np

from serl_launcher.vision.resnet_v1 import PreTrainedResNetEncoder
from .model_inputs import transform_observation


def patch_coordinates(shape, size=16, stride=8):
    height, width = shape[:2]
    if size < 1 or stride < 1 or stride > size or min(height, width) < size:
        raise ValueError('Require positive overlapping windows inside the image')
    def starts(length):
        return sorted(set(range(0, length - size + 1, stride)) | {length - size})
    return [(y, x) for y in starts(height) for x in starts(width)]


def occluded_images(image, coordinates, fill, size=16):
    if fill == 'blur':
        replacement = cv2.GaussianBlur(image, (31, 31), 0)
    elif fill == 'mean':
        replacement = np.broadcast_to(image.mean((0, 1)).astype(np.uint8), image.shape)
    else:
        raise ValueError('Unsupported fill')
    variants = np.repeat(image[None], len(coordinates) + 1, axis=0)
    for i, (y, x) in enumerate(coordinates, 1):
        variants[i, y:y + size, x:x + size] = replacement[y:y + size, x:x + size]
    return variants


def aggregate_patches(scores, coordinates, shape, size=16):
    """Average overlapping window scores, preserving one map per metric."""
    scores = np.asarray(scores)
    height, width = shape[:2]
    if scores.ndim != 2 or len(scores) != len(coordinates):
        raise ValueError('Expected [patch, metric] scores')
    heat = np.zeros((scores.shape[1], height, width), np.float32)
    count = np.zeros((height, width), np.float32)
    for (y, x), values in zip(coordinates, scores):
        heat[:, y:y + size, x:x + size] += values[:, None, None]
        count[y:y + size, x:x + size] += 1
    if np.any(count == 0):
        raise ValueError('Occlusion grid leaves pixels uncovered')
    return heat / count


@jax.jit
def shared_outputs(core, observations, recorded_actions):
    dist, captured = core.state.apply_fn(
        {'params': core.state.params}, observations, name='actor', train=False,
        capture_intermediates=lambda module, method: (
            isinstance(module, PreTrainedResNetEncoder) and method == '__call__'),
        mutable=['intermediates'])
    features = jax.tree_util.tree_leaves(captured)
    if len(features) != 1:
        raise ValueError('This diagnostic requires exactly one visual encoder')
    q = core.forward_critic(observations, recorded_actions, rng=None, train=False).mean(0)
    return dist.mode(), features[0], q


def evaluate_occlusions(model, row, fill, coordinates, batch_size=64, size=16):
    image = row['observations']['wrist_left'][0]
    variants = occluded_images(image, coordinates, fill, size)
    outputs = [[], [], []]
    for start in range(0, len(variants), batch_size):
        part = variants[start:start + batch_size]
        count = len(part)
        part = np.concatenate((part, np.repeat(part[-1:], batch_size-count, axis=0)))
        obs = dict(state=np.repeat(row['observations']['state'][None], batch_size, axis=0),
                   wrist_left=part[:, None])
        obs = transform_observation(obs, model.inputs, model.image_keys)
        result = shared_outputs(model.agent, obs, np.repeat(row['actions'][None], batch_size, axis=0))
        for destination, values in zip(outputs, result):
            destination.append(np.asarray(values)[:count])
    actions, features, q = [np.concatenate(parts) for parts in outputs]
    if features.shape[1:] != (256,):
        raise ValueError('Expected 256 visual features, before proprioception concatenation')
    scores = np.stack((np.mean((features[1:]-features[0])**2, axis=-1),
                       np.mean((actions[1:]-actions[0])**2, axis=-1),
                       np.abs(q[1:]-q[0])), axis=-1)
    if not np.isfinite(scores).all():
        raise FloatingPointError('Nonfinite occlusion response')
    return scores, actions[0], float(q[0]), float(np.linalg.norm(features[0]))
