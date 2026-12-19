"""Training-only sampling of annotated negatives just before insertion."""
import numpy as np


def sampling_config(window=0, fraction=0.0):
    if window < 0 or not 0 <= fraction <= 1:
        raise ValueError('Require nonnegative window and fraction in [0, 1]')
    if fraction and not window:
        raise ValueError('Hard negative sampling requires a positive window')
    return dict(hard_negative_window=int(window), hard_negative_fraction=float(fraction))


def negative_pools(episode_ids, steps, labels, ranges, window):
    """Index only loaded frames; never relabel positives or cross episodes.

    Windows are [max(0, insertion_start-window), insertion_start). Multiple
    windows are unioned. Other insertion intervals inside a window stay positive.
    Steps refer to recorded policy transitions, not the camera's frame counter.
    """
    ids = np.asarray(episode_ids)
    steps = np.asarray(steps)
    labels = np.asarray(labels)
    if ids.shape != steps.shape or ids.shape != labels.shape:
        raise ValueError('Frame index arrays must have identical shapes')
    hard = np.zeros(labels.shape, dtype=bool)
    for eid in dict.fromkeys(episode_ids):
        for interval in ranges[eid]:
            if interval['label'] == 'inserted':
                start = interval['start']
                hard |= ((ids == eid) & (steps >= max(0, start - window))
                         & (steps < start) & (labels == 0))
    return np.flatnonzero(hard), np.flatnonzero((labels == 0) & ~hard)


def sample_balanced(rng, positive, negative, hard, ordinary, batch_size, fraction):
    if batch_size < 2 or batch_size % 2 or not len(positive) or not len(negative):
        raise ValueError('Require even batch size and both classes')
    half = batch_size // 2
    pos = rng.choice(positive, half)
    if not fraction:
        # Keep the original uniform sampler's random stream exactly unchanged.
        return np.r_[pos, rng.choice(negative, half)]
    hard_count = int(np.floor(half * fraction + .5))
    if hard_count and not len(hard):
        raise ValueError('No eligible pre-insertion negatives in training split')
    if half - hard_count and not len(ordinary):
        raise ValueError('No ordinary negatives in training split')
    return np.r_[pos, rng.choice(hard, hard_count),
                 rng.choice(ordinary, half - hard_count)]
