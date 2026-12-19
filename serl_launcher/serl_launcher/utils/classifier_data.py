"""Episode-separated visual labels and threshold/statistical evaluation."""

import json
from pathlib import Path

import numpy as np

from nubelax_sim.episode_data import load_episode
from serl_launcher.utils.offline_training import sha256


class ClassifierData:
    def __init__(self, manifest_path, split, training=False, state_history=0, history_period_s=None,
                 history_interpolation='linear', history_source='observations'):
        if state_history < 0:
            raise ValueError('History length must be nonnegative')
        manifest_path = Path(manifest_path)
        root = manifest_path.parent
        manifest = json.loads(manifest_path.read_text())
        dataset = json.loads((root / 'manifest.json').read_text())
        if dataset['status'] != 'passed':
            raise ValueError('Cannot train from an incomplete dataset')
        records = {r['episode_id']: r for r in dataset['episodes']}
        split_sets = [set(r['episode_id'] for r in manifest['splits'][name])
                      for name in ('train', 'validation', 'test')]
        if any(split_sets[i] & split_sets[j] for i in range(3) for j in range(i)):
            raise ValueError('Classifier episodes overlap across splits')
        pictures = {'wrist_1': [], 'wrist_2': []}
        states = []
        labels, episodes, indices, providers = [], [], [], []
        self.observability = []
        self.additional_negative_frames = 0
        self.episode_files = {}
        for entry in manifest['splits'][split]:
            identifier = entry['episode_id']
            record = records[identifier]
            path = root / entry['file']
            if sha256(path) != record['sha256']:
                raise ValueError('Episode hash mismatch')
            data = load_episode(path)
            infos = json.loads(str(data['infos_json']))
            positives = [i for i, info in enumerate(infos) if info['succeed']]
            if positives != entry['positive_observation_indices'] or len(infos) != entry['observations']:
                raise ValueError('Labels refer to the wrong observation')
            n = len(infos)
            if positives != ([n-1] if record['succeed'] else []):
                raise ValueError('Each success episode must have exactly one positive terminal observation')
            if training:
                # Keep all real near-terminal frames, plus uniformly spaced approach states.
                selected = sorted(set(np.linspace(0, n-1, 10, dtype=int).tolist() +
                                      list(range(max(0, n-21), n)) + positives))
            else:
                selected = list(range(n))  # Full natural frame distribution for validation/test.
            for key in pictures:
                pictures[key].append(data['obs_' + key][selected])
            if state_history:
                if history_source == 'controller_1khz':
                    history_path = root / entry['state_history_file']
                    if sha256(history_path) != entry['state_history_sha256']:
                        raise ValueError('Controller history hash mismatch')
                    with np.load(history_path, allow_pickle=False) as history_data:
                        dense = history_data['state_history']
                        if (dense.shape != (n, state_history, 19) or dense.dtype != np.float32 or
                                not np.isfinite(dense).all() or
                                str(history_data['episode_sha256']) != record['sha256'] or
                                int(history_data['period_ns']) != int(round(history_period_s*1e9)) or
                                not np.array_equal(history_data['timestamps_ns'], data['observation_timestamp_ns']) or
                                not np.allclose(dense[:, -1], data['obs_state'][:, 0], rtol=0, atol=1e-7)):
                            raise ValueError('Controller history does not match the recorded observations')
                        states.append(dense[selected])
                elif history_source != 'observations':
                    raise ValueError('Unknown state history source')
                elif history_period_s is None:
                    history_indices = np.maximum(np.asarray(selected)[:, None] +
                                                 np.arange(1-state_history, 1)[None, :], 0)
                    states.append(data['obs_state'][history_indices, 0])
                else:
                    from nubelax_sim.reward_history import resample_state_history
                    states.append(np.stack([resample_state_history(
                        data['obs_state'][max(0, i-state_history-1):i+1, 0],
                        data['observation_timestamp_ns'][max(0, i-state_history-1):i+1],
                        state_history, history_period_s, history_interpolation) for i in selected]))
            labels.extend(float(i in positives) for i in selected)
            episodes.extend([identifier] * len(selected))
            providers.extend([record.get('provider', dataset.get('source', 'unspecified'))] * len(selected))
            indices.extend(selected)
            self.episode_files[identifier] = str(path.resolve())
            if training and 'hard_negative_file' in entry:
                negative_path = root / entry['hard_negative_file']
                if sha256(negative_path) != entry['hard_negative_sha256']:
                    raise ValueError('Measured boundary frame hash mismatch')
                with np.load(negative_path, allow_pickle=False) as negative:
                    if (history_source != 'controller_1khz' or
                            str(negative['episode_sha256']) != record['sha256'] or
                            negative['state'].shape != (2,state_history,19) or
                            negative['state'].dtype != np.float32 or
                            not np.isfinite(negative['state']).all() or
                            any(negative[key].shape != (2,1,128,128,3) or
                                negative[key].dtype != np.uint8 for key in pictures) or
                            not np.array_equal(negative['timestamps_ns'],
                                               data['observation_timestamp_ns'][-1] - np.array([2000000,1000000])) or
                            not np.allclose(negative['hold_s'],[.198,.199],rtol=0,atol=1e-8)):
                        raise ValueError('Invalid measured near-boundary negatives')
                    for key in pictures:
                        pictures[key].append(negative[key])
                    states.append(negative['state'])
                labels.extend([0.,0.]);episodes.extend([identifier]*2)
                providers.extend([record.get('provider',dataset.get('source','unspecified'))]*2)
                indices.extend([-198,-199])
                self.additional_negative_frames += 2
            if positives:
                final = positives[-1]
                difference = np.concatenate([
                    (data['obs_' + k][final].astype(int) - data['obs_' + k][final-1].astype(int)).ravel()
                    for k in pictures])
                self.observability.append({
                    'episode_id': identifier, 'positive_frame': final, 'negative_frame': final-1,
                    'identical_pixels_fraction': float(np.mean(difference == 0)),
                    'max_rgb_difference': int(np.max(np.abs(difference))),
                    'mean_rgb_difference': float(np.mean(np.abs(difference))),
                    'positive_hold_s': infos[final]['success_hold_s'],
                    'negative_hold_s': infos[final-1]['success_hold_s'],
                })
        self.images = {k: np.concatenate(v) for k, v in pictures.items()}
        if state_history:
            self.images['state'] = np.concatenate(states)
        self.labels = np.asarray(labels, np.float32)
        self.episodes = np.asarray(episodes)
        self.frame_indices = np.asarray(indices)
        self.providers = np.asarray(providers)
        self.positive_indices = np.flatnonzero(self.labels == 1)
        self.negative_indices = np.flatnonzero(self.labels == 0)
        self.summary = {'split': split, 'episodes': len(manifest['splits'][split]),
                        'state_history': state_history,
                        'history_period_s': history_period_s,
                        'history_interpolation': history_interpolation,
                        'history_source': history_source,
                        'additional_measured_negative_frames': self.additional_negative_frames,
                        'positive_episodes': len(set(self.episodes[self.labels == 1])),
                        'frames': len(labels), 'positive_frames': len(self.positive_indices),
                        'negative_frames': len(self.negative_indices),
                        'negative_sampling': '10 uniform plus last 21 frames per episode' if training else 'all frames'}
        if not len(self.positive_indices) or not len(self.negative_indices):
            raise ValueError('Both visual classes are required')

    def observations(self, indices):
        return {k: value[indices] for k, value in self.images.items()}

    def balanced_batch(self, rng, batch_size):
        n = batch_size // 2
        indices = np.r_[rng.choice(self.positive_indices, n),
                        rng.choice(self.negative_indices, batch_size-n)]
        return self.observations(indices), self.labels[indices, None]


def confusion(labels, probabilities, threshold):
    positive = np.asarray(labels, bool)
    predicted = np.asarray(probabilities) >= threshold
    return np.array([np.sum(predicted & positive), np.sum(predicted & ~positive),
                     np.sum(~predicted & positive), np.sum(~predicted & ~positive)], dtype=int)


def rates(counts):
    tp, fp, fn, tn = (int(v) for v in counts)
    precision = tp / (tp+fp) if tp+fp else 0.
    recall = tp / (tp+fn) if tp+fn else 0.
    return {'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
            'precision': precision, 'recall': recall,
            'f1': 2*precision*recall/(precision+recall) if precision+recall else 0.,
            'confusion_matrix': [[tn, fp], [fn, tp]], 'matrix_axes': 'rows true 0/1, columns predicted 0/1'}


def select_threshold(labels, probabilities, providers=None, policy='max_recall'):
    """Choose on validation only. Prefer both gates, otherwise maximum F1."""
    labels, probabilities = np.asarray(labels, int), np.asarray(probabilities)
    if not np.isfinite(probabilities).all() or not labels.sum():
        raise ValueError('Invalid validation probabilities/labels')
    order = np.argsort(-probabilities, kind='stable')
    sorted_p, sorted_y = probabilities[order], labels[order]
    ends = np.r_[np.flatnonzero(np.diff(sorted_p) != 0), len(sorted_p)-1]
    tp = np.cumsum(sorted_y)[ends]
    precision = tp / (ends+1)
    recall = tp / labels.sum()
    f1 = 2 * precision * recall / np.maximum(precision+recall, 1e-12)
    if policy not in ('max_recall', 'precision_first'):
        raise ValueError('Unknown threshold selection policy')
    recall_target = .95 if policy == 'precision_first' else .90
    eligible = (precision >= .98) & (recall >= recall_target)
    if providers is not None and len(set(providers)) > 1:
        for provider in sorted(set(providers)):
            member = np.asarray(providers)[order] == provider
            positives = np.cumsum(sorted_y * member)[ends]
            predicted = np.cumsum(member)[ends]
            eligible &= ((positives / np.maximum(predicted, 1) >= .98) &
                         (positives / max(int(np.sum(sorted_y * member)), 1) >= recall_target))
    if eligible.any():
        candidates = np.flatnonzero(eligible)
        if policy == 'precision_first':
            candidates = candidates[precision[candidates] == precision[candidates].max()]
        index = candidates[np.argmax(recall[candidates])]
        rule = 'maximum recall subject to validation precision>=0.98 and recall>=0.90 (also per provider when grouped)'
        if policy == 'precision_first':
            rule = 'maximize validation precision, then recall; require per-provider recall>=0.95 and precision>=0.98'
    else:
        index = int(np.argmax(f1))
        rule = 'no threshold meets validation gates; maximum validation F1 diagnostic only'
    boundary = ends[index]
    upper = float(sorted_p[boundary])
    lower = float(sorted_p[boundary + 1]) if boundary + 1 < len(sorted_p) else 0.
    # Any point in this interval has the same validation confusion matrix.
    # Use its interior, avoiding calibration exactly on one positive sample.
    fraction = .75 if policy == 'precision_first' else .5
    return lower + fraction*(upper-lower), rule + f'; fraction {fraction} inside equivalent validation interval'


def evaluation_metrics(data, probabilities, threshold, bootstrap_seed=0):
    result = rates(confusion(data.labels, probabilities, threshold))
    result.update(threshold=threshold, frames=len(data.labels), episodes=len(set(data.episodes)))
    grouped = np.stack([confusion(data.labels[data.episodes == identifier],
                                 probabilities[data.episodes == identifier], threshold)
                        for identifier in sorted(set(data.episodes))])
    rng = np.random.default_rng(bootstrap_seed)
    bootstrap = grouped[rng.integers(len(grouped), size=(1000, len(grouped)))].sum(axis=1)
    precision = bootstrap[:, 0] / np.maximum(bootstrap[:, 0]+bootstrap[:, 1], 1)
    recall = bootstrap[:, 0] / np.maximum(bootstrap[:, 0]+bootstrap[:, 2], 1)
    result['episode_cluster_bootstrap_95ci'] = {
        'resamples': 1000, 'precision': np.quantile(precision, [.025, .975]).tolist(),
        'recall': np.quantile(recall, [.025, .975]).tolist(),
        'zero_predicted_positive_resamples': int(np.sum(bootstrap[:, 0]+bootstrap[:, 1] == 0)),
    }
    false = np.flatnonzero((probabilities >= threshold) & (data.labels == 0))
    false = false[np.argsort(-probabilities[false])]
    result['false_positives'] = [
        {'episode_id': str(data.episodes[i]), 'observation_index': int(data.frame_indices[i]),
         'score': float(probabilities[i]), 'file': data.episode_files[str(data.episodes[i])]}
        for i in false[:20]]
    result['quality_gate'] = result['precision'] >= .98 and result['recall'] >= .9
    if hasattr(data, 'providers'):
        result['by_provider'] = {}
        for provider in sorted(set(data.providers)):
            member = data.providers == provider
            item = rates(confusion(data.labels[member], probabilities[member], threshold))
            item['episodes'] = len(set(data.episodes[member]))
            item['quality_gate'] = item['precision'] >= .98 and item['recall'] >= .9
            result['by_provider'][str(provider)] = item
            result['quality_gate'] &= item['quality_gate']
    return result
