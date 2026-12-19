"""Resume contracts and diagnostics for offline visual reward training."""
import numpy as np


def best_prior_checkpoint(previous_run, resume, metadata):
    """Carry forward the best saved model, not merely the resume model's score."""
    import json
    from pathlib import Path
    from .episodes import file_hash
    from .visual_reward_sampling import sampling_config
    selected = Path(resume).resolve()
    score = metadata['validation_bce']
    pointer = Path(previous_run) / 'best.json'
    if not pointer.exists():
        return selected, score
    previous_best = json.loads(pointer.read_text())
    candidate = Path(previous_best['checkpoint'])
    candidate_meta = json.loads((candidate / 'metadata.json').read_text())
    # Resuming an earlier snapshot must not use a future model for selection.
    if candidate_meta['step'] > metadata['step']:
        return selected, score
    for field in ('kind', 'contract', 'image_keys', 'seed', 'reward_threshold', 'reward_comparison'):
        if candidate_meta[field] != metadata[field]:
            raise ValueError('Previous best checkpoint contract differs: ' + field)
    if candidate_meta.get('training_sampling', sampling_config()) != metadata.get('training_sampling', sampling_config()):
        raise ValueError('Previous best checkpoint sampler differs')
    if (file_hash(candidate / 'state.msgpack') != candidate_meta['state_sha256']
            or previous_best['validation_bce'] != candidate_meta['validation_bce']):
        raise ValueError('Previous best checkpoint or score changed')
    if candidate_meta['validation_bce'] < score:
        selected, score = candidate.resolve(), candidate_meta['validation_bce']
    return selected, score


def check_resume_contract(current, previous, metadata, batch_size):
    if current.get('selection', 'validation_bce') != previous.get('selection', 'validation_bce'):
        raise ValueError('Resume model selection changed')
    if current.get('training_ranges', {}) != previous.get('training_ranges', {}):
        raise ValueError('Resume training ranges changed')
    if current.get('classifier_input', {}).get('size',128) != previous.get('classifier_input', {}).get('size',128) or current.get('classifier_input', {}).get('size',128) != metadata.get('classifier_input', {}).get('size',128):
        raise ValueError('Resume classifier resolution differs')
    for name in ('groups', 'effective_ranges', 'commit_sha256', 'contract',
                 'image_keys', 'visual_history', 'negative_source', 'seed',
                 'frame_sampling', 'reward_rule'):
        if current[name] != previous[name]:
            raise ValueError('Resume dataset changed: ' + name)
    from .visual_reward_sampling import sampling_config
    sampler = current.get('training_sampling', sampling_config())
    if (sampler != previous.get('training_sampling', sampling_config())
            or sampler != metadata.get('training_sampling', sampling_config())):
        raise ValueError('Resume training sampler changed; start a separate experiment')
    if sampler['hard_negative_fraction'] and 'numpy_rng_state' not in metadata:
        raise ValueError('Hard negative resume requires saved random state')
    # Annotation paths can differ in a new immutable snapshot; content cannot.
    if sorted(current['annotation_sha256'].values()) != sorted(previous['annotation_sha256'].values()):
        raise ValueError('Resume annotation contents changed')
    if (metadata['kind'] != 'visual-inserted-classifier'
            or metadata['contract'] != current['contract']
            or metadata['seed'] != current['seed']
            or metadata['reward_threshold'] != current['reward_rule']['threshold']
            or metadata.get('reward_comparison') != '>'):
        raise ValueError('Resume checkpoint contract changed')
    # The first pilot only supported batch_size=32 and did not save this field.
    if metadata.get('batch_size', 32) != batch_size:
        raise ValueError('Keep the original batch size for deterministic resume')


def sampling_streams(seed, step, positive, negative, batch_size, metadata):
    import jax
    rng = np.random.default_rng(seed)
    key = jax.random.PRNGKey(seed + 1)
    if 'numpy_rng_state' in metadata and 'jax_rng_key' in metadata:
        rng.bit_generator.state = metadata['numpy_rng_state']
        key = np.asarray(metadata['jax_rng_key'], dtype=np.uint32)
        return rng, key, 'checkpoint_rng'
    # Legacy pilot used exactly these draws each update; no other training draws.
    for _ in range(step):
        rng.choice(positive, batch_size // 2)
        rng.choice(negative, batch_size // 2)
        key, _ = jax.random.split(key)
    return rng, key, 'legacy_replayed_rng' if step else 'fresh_rng'


def binary_metrics(probabilities, labels, threshold):
    pred = np.asarray(probabilities) > threshold
    truth = np.asarray(labels) == 1
    tp = int((pred & truth).sum())
    fp = int((pred & ~truth).sum())
    fn = int((~pred & truth).sum())
    tn = int((~pred & ~truth).sum())
    return dict(tp=tp, fp=fp, fn=fn, tn=tn,
                accuracy=(tp + tn) / max(1, tp + fp + fn + tn),
                balanced_accuracy=.5 * (tp / max(1, tp + fn) + tn / max(1, tn + fp)),
                false_positive_rate=fp / max(1, fp + tn),
                precision=tp / max(1, tp + fp), recall=tp / max(1, tp + fn))


def plot_curve(records, output):
    """A stable plot artifact updated after each full validation pass."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from pathlib import Path
    output = Path(output)
    if not any(r.get('validation_bce') is not None for r in records):
        fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
        for field, label in [('train_window_bce', 'Training minibatches (augmented)'),
                             ('train_monitor_bce', 'Fixed training monitor (no augmentation)')]:
            ax.plot([r['step'] for r in records], [r[field] for r in records], label=label)
        ax.set(xlabel='Total optimizer updates', ylabel='BCE',
               title='Fixed-budget training: test evaluated only after final checkpoint')
        ax.legend(); ax.grid(alpha=.2)
        tmp = output.with_suffix('.tmp.png')
        fig.savefig(tmp, dpi=130); plt.close(fig); tmp.replace(output)
        return
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    steps = [r['step'] for r in records]
    axes[0].plot(steps, [r['validation_bce'] for r in records], label='Validation (all frames)')
    monitor = [r for r in records if 'train_monitor_bce' in r]
    axes[0].plot([r['step'] for r in monitor], [r['train_monitor_bce'] for r in monitor],
                 label='Fixed train monitor (balanced)')
    axes[0].set(ylabel='BCE', title='No augmentation/dropout during evaluation')
    classified = [r for r in records if 'validation_precision' in r]
    for name in ('precision', 'recall'):
        axes[1].plot([r['step'] for r in classified],
                     [r['validation_' + name] for r in classified], label=name)
    axes[1].set(ylim=(0, 1.02), title='Validation frame metrics, p > 0.85')
    axes[2].plot([r['step'] for r in classified],
                 [r['validation_false_first_episodes'] for r in classified], label='False first trigger')
    axes[2].plot([r['step'] for r in classified],
                 [r['validation_missed_positive_episodes'] for r in classified], label='Missed positive episode')
    axes[2].set(ylabel='Episodes', title='Validation sequence diagnostics')
    for ax in axes:
        ax.set_xlabel('Total optimizer updates')
        ax.legend(fontsize=8)
        ax.grid(alpha=.2)
    fig.suptitle('Visual reward classifier continuation: no live reward activation')
    tmp = output.with_suffix('.tmp.png')
    fig.savefig(tmp, dpi=130)
    plt.close(fig)
    tmp.replace(output)
