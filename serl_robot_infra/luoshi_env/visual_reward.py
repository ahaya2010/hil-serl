"""Reviewed visual labels and explicit reward gates, independent of hardware.

InsertionRewardGate implements insertion-only completion. CycleRewardGate is
retained for historical full-cycle experiments. Neither proves electrical contact.
"""
from dataclasses import dataclass


def validate_ranges(ranges, steps):
    if not isinstance(ranges,list):
        raise ValueError('Ranges must be a list')
    occupied=set()
    for item in ranges:
        if set(item)!={'start','end','label'} or item['label'] not in ('inserted','clear','not_inserted'):
            raise ValueError('Use inserted, not_inserted or legacy clear labels with [start,end) bounds')
        start,end=item['start'],item['end']
        if type(start) is not int or type(end) is not int or not 0<=start<end<=steps:
            raise ValueError('Invalid step range')
        indices=set(range(start,end))
        if indices&occupied:
            raise ValueError('Overlapping labels')
        occupied.update(indices)
    return ranges


@dataclass
class InsertionRewardGate:
    """One strict probability crossing gives reward 1 and latches termination.

    Construct a new gate for each episode. A caller must stop accepting task
    transitions when terminated becomes true; this class does not move a robot.
    """
    threshold: float = .85
    terminated: bool = False

    def __post_init__(self):
        if not .5 < self.threshold < 1:
            raise ValueError('Invalid insertion reward threshold')

    def update(self, inserted_probability):
        import math
        p = float(inserted_probability)
        if not math.isfinite(p) or not 0 <= p <= 1:
            raise ValueError('Invalid visual probability')
        if not self.terminated and p > self.threshold:
            self.terminated = True
            return 1.
        return 0.


def insertion_reward_trace(next_observation_probabilities, threshold=.85):
    """Return a derived transition prefix without mutating recorded episodes.

    Each probability must describe the NEXT observation of that transition.
    None means no visual success was found; it does not turn an old y into success.
    """
    gate = InsertionRewardGate(threshold=threshold)
    rewards = []
    for probability in next_observation_probabilities:
        rewards.append(gate.update(probability))
        if gate.terminated:
            return dict(stop_exclusive=len(rewards), rewards=rewards,
                        dones=[False] * (len(rewards)-1) + [True],
                        masks=[1.] * (len(rewards)-1) + [0.])
    return None


def complete_insertion_ranges(ranges, steps):
    """Use human-confirmed exhaustive insertion intervals; complement is negative.

    This is opt-in for a reviewed dataset, never an inference from episode y/f.
    The original annotations are left untouched. Bounds remain [start, end).
    """
    if type(steps) is not int or steps < 1:
        raise ValueError('Require a positive episode length')
    validate_ranges(ranges, steps)
    positives = sorted((dict(r) for r in ranges if r['label'] == 'inserted'),
                       key=lambda r: r['start'])
    result = []
    cursor = 0
    for interval in positives:
        if cursor < interval['start']:
            result.append(dict(start=cursor, end=interval['start'], label='not_inserted'))
        result.append(interval)
        cursor = interval['end']
    if cursor < steps:
        result.append(dict(start=cursor, end=steps, label='not_inserted'))
    return result


def classifier_split(entries, seed=44, minimum_episodes=12,
                     validation_episodes=None, test_episodes=None):
    """Keep episodes disjoint and require both classes in each pilot split.

    Individual episodes may contain only positives or only negatives. Only
    ranges supplied by the caller are used. Complement generation is a separate,
    explicit operation requiring exhaustive insertion annotations.
    """
    import random
    entries = [e for e in entries if e['ranges']]
    if len({e['episode_id'] for e in entries}) != len(entries):
        raise ValueError('Duplicate annotated episode')
    if len(entries) < minimum_episodes:
        raise ValueError(f'Need at least {minimum_episodes} annotated episodes for a pilot; currently {len(entries)}')
    n = max(2, round(.2 * len(entries)))
    nval = n if validation_episodes is None else validation_episodes
    ntest = n if test_episodes is None else test_episodes
    if (type(nval) is not int or type(ntest) is not int or nval < 0 or ntest < 0 or nval + ntest < 1
            or nval + ntest >= len(entries)):
        raise ValueError('Invalid train/validation/test episode counts')
    rng = random.Random(seed)
    for _ in range(256):
        candidate = list(entries)
        rng.shuffle(candidate)
        groups = dict(train=candidate[nval+ntest:])
        if nval:
            groups['validation'] = candidate[:nval]
        if ntest:
            groups['test'] = candidate[nval:nval+ntest]
        if all({r['label'] == 'inserted' for e in group for r in e['ranges']} == {False, True}
               for group in groups.values()):
            return groups
    raise ValueError('Cannot form episode-disjoint train/validation/test sets with both classes. '
                     'Add reviewed not_inserted ranges across more episodes; unlabeled frames are not negatives.')


@dataclass
class CycleRewardGate:
    """Explicitly reset per episode; uncertain evidence resets consecutive counts."""
    inserted_threshold: float = .9
    clear_threshold: float = .9
    consecutive: int = 5
    inserted_seen: bool = False
    rewarded: bool = False
    count: int = 0

    def __post_init__(self):
        if not .5<self.inserted_threshold<1 or not .5<self.clear_threshold<1 or self.consecutive<1:
            raise ValueError('Invalid cycle reward gate settings')

    def update(self, inserted_probability):
        import math
        p=float(inserted_probability)
        if not math.isfinite(p) or not 0<=p<=1:
            raise ValueError('Invalid visual probability')
        if self.rewarded:
            return 0.
        condition=p>=self.inserted_threshold if not self.inserted_seen else 1-p>=self.clear_threshold
        self.count=self.count+1 if condition else 0
        if self.count>=self.consecutive:
            self.count=0
            if not self.inserted_seen:
                self.inserted_seen=True
            else:
                self.rewarded=True
                return 1.
        return 0.
