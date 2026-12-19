"""Explicitly reviewed human supervision, with history from complete episodes."""
import json

import numpy as np

from .model_inputs import history_records


def review_spec(path, split):
    spec = json.loads(path.read_text())
    if spec.get('schema') != 'luoshi-bc-corrections-v1' or not spec.get('entries'):
        raise ValueError('Expected nonempty reviewed correction manifest')
    if not split:
        raise ValueError('Corrections require a frozen demo split')
    protected = set().union(*(set(split[k]) for k in
        ('training_episode_ids', 'validation_episode_ids', 'test_episode_ids')))
    seen = set()
    for entry in spec['entries']:
        eid = entry['episode_id']
        if eid in seen or eid in protected:
            raise ValueError('Duplicate correction episode or overlap with demo split')
        seen.add(eid)
        if entry.get('decision') not in ('include', 'exclude') or not entry.get('reason'):
            raise ValueError('Every correction episode requires an explicit review decision/reason')
        if not isinstance(entry.get('commit_sha256'), str) or len(entry['commit_sha256']) != 64:
            raise ValueError('Review must pin the original commit hash')
        ranges = entry.get('ranges', [])
        if bool(ranges) != (entry['decision'] == 'include'):
            raise ValueError('Only included episodes must have nonempty half-open ranges')
        previous = -1
        for bounds in ranges:
            if (len(bounds) != 2 or any(type(v) is not int for v in bounds)
                    or not 0 <= bounds[0] < bounds[1] or bounds[0] < previous):
                raise ValueError('Correction ranges must be sorted, disjoint [start,end) steps')
            previous = bounds[1]
    if not any(e['decision'] == 'include' for e in spec['entries']):
        raise ValueError('No approved correction episodes')
    return spec


def correction_rows(records, manifests, spec, length, image_keys):
    """History includes preceding policy/hold frames; labels are reviewed humans only."""
    if spec is None:
        return []
    result = []
    by_id = {m['episode_id']: m for m in manifests}
    for entry in spec['entries']:
        if entry['decision'] != 'include':
            continue
        eid = entry['episode_id']
        manifest = by_id[eid]
        if manifest['mode'] != 'online' or manifest['final']['outcome'] not in ('success', 'failure'):
            raise ValueError('Correction episode must be a completed online episode')
        raw = [r for r in records if r['infos']['episode_id'] == eid]
        if not raw or [r['infos']['step'] for r in raw] != list(range(len(raw))):
            raise ValueError('Correction history requires complete contiguous episodes')
        selected = []
        for start, end in entry['ranges']:
            if end > len(raw):
                raise ValueError('Correction range exceeds episode')
            selected.extend(range(start, end))
        for i in selected:
            info = raw[i]['infos']
            if info['action_source'] != 'human' or info['takeover_id'] <= 0:
                raise ValueError('Reviewed correction contains policy/hold/pre-policy labels')
        full = history_records(raw, length, image_keys)
        result.extend(full[i] for i in selected)
    return result


def sample_bc(demos, corrections, batch_size, fraction, rng):
    if not np.isfinite(fraction) or not 0 <= fraction < 1:
        raise ValueError('Correction fraction must be finite in [0,1)')
    count = int(round(batch_size * fraction))
    if fraction and (not corrections or not 0 < count < batch_size):
        raise ValueError('Batch must contain both demo and approved correction samples')
    def draw(pool, n):
        return [pool[i] for i in rng.integers(len(pool), size=n)]
    selected = draw(demos, batch_size-count) + draw(corrections, count)
    if count:
        rng.shuffle(selected)
    return selected, dict(demo=batch_size-count, correction=count)
