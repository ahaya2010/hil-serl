"""Frozen, episode-disjoint SAC data from verified common-session commits."""
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .episodes import file_hash, read_buffers
from .model_inputs import history_records
from .training_ranges import load_ranges, apply_ranges


def make_split(audit, bc_metadata, buffers, seed=43):
    if audit.get('status') != 'completed':
        raise ValueError('Full online audit must finish before freezing training data')
    old = bc_metadata['training_data']['frozen_split']
    rng = np.random.default_rng(seed)
    train, validation = [], []
    entries = {r['episode_id']: r for r in audit['results'] if r['eligible']}
    if not entries:
        raise ValueError('No verified completed online episodes')
    for outcome in ('success','failure'):
        ids = sorted(eid for eid,r in entries.items() if r['outcome']==outcome)
        rng.shuffle(ids)
        n = min(len(ids)-1,max(1,round(.2*len(ids)))) if len(ids)>1 else 0
        validation.extend(ids[:n]); train.extend(ids[n:])
    if not train or not validation:
        raise ValueError('Need disjoint online train and validation episodes')
    protected = set(old['validation_episode_ids']+old['test_episode_ids'])
    demos = old['training_episode_ids']
    if (set(entries)&set().union(protected,demos) or set(train)&set(validation)):
        raise ValueError('Online/demo split overlap')
    hashes = dict(old['commit_sha256'])
    hashes.update({eid:r['commit_sha256'] for eid,r in entries.items()})
    for eid,expected in hashes.items():
        if file_hash(Path(buffers)/'commits'/(eid+'.json')) != expected:
            raise ValueError('Commit changed since audit/BC split: '+eid)
    return dict(schema='luoshi-sac-split-v1',demo_train=demos,
        demo_validation=old['validation_episode_ids'],demo_test=old['test_episode_ids'],
        online_train=sorted(train),online_validation=sorted(validation),commit_sha256=hashes,
        online_outcomes={eid:r['outcome'] for eid,r in entries.items()},seed=seed,
        training_ranges=load_ranges(buffers))


def load_pools(buffers, split, task, history_length, insertion_manifest=None, image_keys=None):
    """Build histories before selecting corrections; never stitch sparse segments."""
    from .model_cameras import select_image_keys
    keys = select_image_keys(task, image_keys)
    ids = set().union(*(set(split[g]) for g in ('demo_train','online_train','demo_validation','online_validation','demo_test')))
    ranges = load_ranges(buffers, split.get('training_ranges', {}),episode_ids=ids)
    pools = dict(human=[], online=[], validation=[], online_validation=[], framewise_validation=[])
    counts = Counter()
    groups = [('demo_train','human'),('online_train','online'),('demo_validation','validation'),
              ('online_validation','online_validation')]
    for group,destination in groups:
        for eid in split[group]:
            marker = Path(buffers)/'commits'/(eid+'.json')
            if file_hash(marker) != split['commit_sha256'][eid]:
                raise ValueError('Commit changed: '+eid)
            manifest = json.loads(marker.read_text())
            if manifest['contract_sha256'] != task['contract_sha256']:
                raise ValueError('BC and replay contracts differ')
            if manifest['final']['outcome'] not in ('success','failure'):
                raise ValueError('Incomplete episode selected')
            data = read_buffers(Path(buffers),episode_ids={eid})
            rows = data['buffer']
            if group=='demo_train' and len(data['demo_buffer'])!=len(rows):
                raise ValueError('BC demo split is not a complete successful human demo')
            # Sequence metadata differentiates preset retreat from SpaceMouse.
            from usb_insertion.recording import read_steps
            scripted = {m['command']['sequence'] for _,m in read_steps(Path(manifest['episode_path']), array_keys=())
                        if m['command'].get('retreat')}
            if insertion_manifest is not None:
                from .insertion_task import project_prefix
                rows = project_prefix(rows, insertion_manifest['episodes'][eid])
                if scripted & set(range(len(rows))):
                    raise ValueError('Preset reset inside insertion prefix: '+eid)
            rows = apply_ranges(rows, ranges)
            if not rows:
                raise ValueError('Training start is after insertion completion: '+eid)
            full = history_records(rows,history_length,keys)
            from .model_inputs import actionable_records
            full = actionable_records(full)
            if not full:
                raise ValueError('Episode contains no actionable transitions: '+eid)
            if destination == 'validation':
                pools['framewise_validation'].extend(full)
            if destination in ('validation','online_validation'):
                # Small fixed diagnostic sample per episode; complete history is retained.
                indices=np.linspace(0,len(full)-1,min(32,len(full)),dtype=int)
                pools[destination].extend(full[i] for i in indices)
            elif destination=='human':
                pools['human'].extend(r for r in full if r['infos']['step'] not in scripted)
            else:
                pools['online'].extend(full)
                pools['human'].extend(r for r in full if r['infos']['action_source']=='human'
                    and r['infos']['takeover_id']>0 and r['infos']['step'] not in scripted)
            counts[group]+=len(full)
            print('loaded',group,eid,len(full),flush=True)
    if any(not v for v in pools.values()):
        raise ValueError('Empty SAC sampling/evaluation pool')
    return pools,dict(counts)


def sample(pools, size, rng):
    if size<2 or size%2:
        raise ValueError('An even batch size is required for explicit 1:1 sampling')
    selected=[]
    for key in ('human','online'):
        selected.extend(pools[key][i] for i in rng.integers(len(pools[key]),size=size//2))
    rng.shuffle(selected)
    return selected


class BalancedReplaySampler:
    """Keep pools 1:1; optionally reserve an exact terminal quota within each.

    No importance correction: this is an explicit changed-distribution experiment.
    Refresh after pool mutations, including capacity eviction at unchanged length.
    """

    def __init__(self, pools, size, terminal_fraction=0.):
        if size < 2 or size % 2 or not 0 <= terminal_fraction <= 1:
            raise ValueError('Require even batch size and terminal fraction in [0,1]')
        quota = size // 2 * terminal_fraction
        if not np.isclose(quota, round(quota)):
            raise ValueError('Per-pool terminal quota must be an integer')
        self.size, self.terminal_fraction = size, terminal_fraction
        self.quota = int(round(quota))
        self.refresh(pools)

    def refresh(self, pools):
        self.pools = pools
        self.groups = {}
        for name in ('human', 'online'):
            if not pools[name]:
                raise ValueError('Empty replay pool: ' + name)
            self.groups[name] = {
                terminal: [r for r in pools[name] if bool(r['dones']) == terminal]
                for terminal in (False, True)
            } if self.terminal_fraction else {}

    def sample(self, rng):
        if self.terminal_fraction == 0:
            return sample(self.pools, self.size, rng)
        selected = []
        for name in ('human', 'online'):
            groups = self.groups[name]
            for terminal, count in ((True, self.quota), (False, self.size // 2 - self.quota)):
                rows = groups[terminal] or self.pools[name]
                selected.extend(rows[i] for i in rng.integers(len(rows), size=count))
        rng.shuffle(selected)
        return selected

    def description(self):
        return dict(pool_fraction=dict(human=.5, online=.5),
                    terminal_fraction=self.terminal_fraction,
                    per_pool_batch=self.size // 2, reserved_terminal_per_pool=self.quota,
                    replacement=True, importance_correction=False,
                    empty_stratum_fallback='whole same pool',
                    strata={name: {str(k): len(v) for k, v in groups.items()}
                            for name, groups in self.groups.items()})


def load_split_snapshot(path, bc_metadata, buffers):
    """Reuse only data partitions from SAC metadata, never model/optimizer state."""
    metadata = json.loads(Path(path).read_text())
    if (metadata.get('contract') != bc_metadata['contract']
            or metadata.get('initialization', {}).get('parent_sha256') != bc_metadata['state_sha256']):
        raise ValueError('Data snapshot must descend from this BC and contract')
    split = metadata['training_data']
    groups = ('demo_train', 'online_train', 'demo_validation', 'online_validation', 'demo_test')
    ids = [eid for group in groups for eid in split[group]]
    if len(ids) != len(set(ids)):
        raise ValueError('Overlapping snapshot partitions')
    old = bc_metadata['training_data']['frozen_split']
    protected = set(old['validation_episode_ids'] + old['test_episode_ids'])
    if protected & set(split['demo_train'] + split['online_train']):
        raise ValueError('BC held-out episodes cannot become SAC training data')
    for eid in ids:
        if Path(eid).name != eid or file_hash(Path(buffers)/'commits'/(eid+'.json')) != split['commit_sha256'][eid]:
            raise ValueError('Snapshot commit changed: ' + eid)
    return split


def pool_summary(pools):
    """Expose reward sparsity and source overlap without counting corrections twice."""
    result = {}
    for name, rows in pools.items():
        result[name] = dict(transitions=len(rows),
            episodes=len({r['infos']['episode_id'] for r in rows}),
            positive_reward_transitions=sum(float(r['rewards']) > 0 for r in rows),
            zero_reward_terminal_transitions=sum(bool(r['dones']) and float(r['rewards']) == 0 for r in rows),
            action_sources=dict(Counter(r['infos']['action_source'] for r in rows)))
    result['human_online_overlap'] = len(
        {(r['infos']['episode_id'], r['infos']['step']) for r in pools['human']}
        & {(r['infos']['episode_id'], r['infos']['step']) for r in pools['online']})
    return result
