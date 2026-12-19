"""Read-only live metadata dashboard. No robot, camera, replay pickle or ML imports."""
import hashlib
import json
import math
from collections import Counter
from datetime import datetime
from pathlib import Path
from threading import Lock
import time
from zoneinfo import ZoneInfo


def stamp():
    return datetime.now(ZoneInfo('Asia/Singapore')).isoformat(timespec='seconds')


def finite(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: finite(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [finite(v) for v in value]
    return value


class JsonCache:
    def __init__(self):
        self.entries = {}
        self.errors = {}

    def read(self, path):
        path = Path(path)
        try:
            st = path.stat()
            key = (st.st_ino, st.st_size, st.st_mtime_ns)
            old = self.entries.get(path)
            if old and old[0] == key:
                return old[1]
            raw = path.read_bytes()
            value = json.loads(raw)
            if not isinstance(value, dict):
                raise ValueError('Expected JSON object')
            self.entries[path] = (key, value, hashlib.sha256(raw).hexdigest())
            self.errors.pop(str(path), None)
            return value
        except FileNotFoundError:
            self.entries.pop(path, None)
            self.errors.pop(str(path), None)
            return {}
        except (OSError, ValueError) as exc:
            self.errors[str(path)] = str(exc)
            # A partially replaced file is unknown, never silently fresh.
            return {}

    def digest(self, path):
        self.read(path)
        entry = self.entries.get(Path(path))
        return entry[2] if entry and str(path) not in self.errors else None


class MetricTail:
    """Read appended complete lines only; handle log truncation/replacement."""
    def __init__(self):
        self.inode = None
        self.offset = 0
        self.rows = []
        self.bad_lines = 0

    def read(self, path):
        try:
            st = path.stat()
        except FileNotFoundError:
            return []
        if self.inode != st.st_ino or st.st_size < self.offset:
            self.rows, self.offset, self.bad_lines = [], 0, 0
            self.inode = st.st_ino
        with path.open('rb') as stream:
            stream.seek(self.offset)
            chunk = stream.read()
        end = chunk.rfind(b'\n') + 1
        self.offset += end
        for line in chunk[:end].splitlines():
            try:
                row = json.loads(line)
                if not isinstance(row, dict) or not isinstance(row.get('step'), (int, float)):
                    raise ValueError('Missing step')
                self.rows.append(row)
            except (ValueError, UnicodeError):
                self.bad_lines += 1
        return self.rows


def lookup(obj, key):
    for part in key.split('.'):
        if not isinstance(obj, dict):
            return None
        obj = obj.get(part)
    return obj


def series(rows, key, limit=1000, scale=1.):
    points = [[r['step'], lookup(r, key) * scale] for r in rows
              if isinstance(lookup(r, key), (int, float)) and math.isfinite(lookup(r, key))]
    if len(points) <= limit:
        return points
    # Keep first/last and local extrema instead of hiding spikes via averaging.
    width = math.ceil(len(points) / ((limit - 2) // 2))
    chosen = {0, len(points)-1}
    for start in range(0, len(points), width):
        group = range(start, min(start + width, len(points)))
        chosen.add(min(group, key=lambda i: points[i][1]))
        chosen.add(max(group, key=lambda i: points[i][1]))
    return [points[i] for i in sorted(chosen)]


def learner_process(pid):
    if not isinstance(pid, int) or pid <= 0:
        return dict(alive=False, reason='没有Learner PID')
    try:
        path = Path('/proc') / str(pid)
        command = (path/'cmdline').read_bytes().replace(b'\x00', b' ').decode(errors='replace')
        status = (path/'stat').read_text().rsplit(')', 1)[1].split()[0]
        matched = 'luoshi_train_sac.py' in command
        return dict(pid=pid, alive=matched and status not in ('Z', 'X'), process_state=status,
                    reason='已核对Learner进程' if matched else 'PID已被其他程序使用')
    except OSError:
        return dict(pid=pid, alive=False, reason='Learner进程不存在或不可读取')


class Dashboard:
    def __init__(self, root, experiment, *, refresh=5, data_refresh=15):
        self.root = Path(root).resolve()
        self.experiment = Path(experiment).resolve()
        self.training = self.experiment / 'training'
        self.buffers = self.root / 'replay'
        self.labels = self.root / 'experiments/visual-reward-labels'
        self.cache = JsonCache()
        self.tail = MetricTail()
        self.lock = Lock()
        self.snapshots = {}
        self.intervals = dict(training=refresh, data=data_refresh)

    def snapshot(self, kind):
        with self.lock:
            old = self.snapshots.get(kind)
            if old and time.monotonic() - old[0] < self.intervals[kind]:
                return old[1]
            began = time.monotonic()
            result = self.training_snapshot() if kind == 'training' else self.data_snapshot()
            result.update(as_of=stamp(), refresh_seconds=self.intervals[kind],
                          scan_seconds=round(time.monotonic()-began, 3),
                          read_errors=dict(self.cache.errors), read_only=True)
            result = finite(result)
            self.snapshots[kind] = (time.monotonic(), result)
            return result

    def incoming(self):
        return {r['episode_id']: r for p in (self.training/'incoming').glob('*-result.json')
                if (r := self.cache.read(p)) and r.get('episode_id')}

    def training_snapshot(self):
        t = self.training
        metrics = self.tail.read(t/'metrics.jsonl')
        checkpoints = []
        for p in sorted((t/'checkpoints').glob('step_*/metadata.json')):
            meta = self.cache.read(p)
            if not meta or not isinstance(meta.get('step'), int):
                continue
            checkpoints.append(dict(step=meta['step'], validation=meta.get('validation', {}),
                                    path=str(p.parent), deployable=meta.get('deployable')))
        checkpoints.sort(key=lambda r: r['step'])
        config = self.cache.read(t/'training-config.json')
        progress = self.cache.read(t/'progress.json')
        latest = self.cache.read(t/'latest.json')
        job = self.cache.read(self.experiment/'job-status.json')
        process = learner_process(job.get('pid'))
        incoming = self.incoming()
        progress_age = time.time()-(t/'progress.json').stat().st_mtime if (t/'progress.json').exists() else None
        fields = ['actor.actor_loss', 'critic.critic_loss', 'temperature.temperature_loss',
                  'critic.predicted_qs', 'critic.target_qs', 'actor.entropy', 'actor.temperature']
        curves = {key: series(metrics, 'metrics.'+key) for key in fields}
        for key in ['normalized_action_mse', 'stationary.normalized_action_mse',
                    'active.normalized_action_mse', 'online_td_diagnostic.critic_loss']:
            curves[key] = series(checkpoints, 'validation.'+key)
        for key in ['active_axis_sign_error', 'action_saturation_fraction']:
            curves[key] = series(checkpoints, 'validation.'+key, scale=100.)
        relabels = [self.cache.read(p) for p in (t/'visual-relabels').glob('*.json')]
        mismatch = [dict(id=r.get('episode_id'), human=r.get('raw_outcome'),
                        visual=r.get('prefix', {}).get('outcome')) for r in relabels
                    if r.get('prefix') and r.get('raw_outcome') != r['prefix'].get('outcome')]
        async_data = self.cache.read(t/'async-data.json')
        return dict(experiment=str(self.experiment), progress=progress, latest=latest,
                    process=process, job=job, progress_age_s=progress_age,
                    metrics_rows=len(metrics), malformed_metric_lines=self.tail.bad_lines,
                    last_metric=metrics[-1] if metrics else None, curves=curves,
                    checkpoints=checkpoints, async_data=async_data,
                    initial_pools=self.cache.read(t/'pool-summary.json'),
                    sampling=self.cache.read(t/'sampling-counts.json'),
                    incoming_counts=dict(Counter(r.get('status', 'unknown') for r in incoming.values())),
                    rejections=[dict(id=e, error=r.get('error'), source_changed=
                        self.cache.digest(self.buffers/'commits'/(e+'.json')) != r.get('commit_sha256'))
                        for e, r in incoming.items() if r.get('status')=='rejected'],
                    visual_outcome_mismatches=mismatch,
                    config={k: config.get(k) for k in ['batch_size','sampling','online_utd','online_capacity',
                        'bc_checkpoint','reward','actor_learner','watch_replay','reward_validation_status']},
                    model=config.get('model', {}), acceptance=self.cache.read(self.experiment/'operator-reward-acceptance.json'))

    def data_snapshot(self):
        commits = {p.stem: (p, m) for p in (self.buffers/'commits').glob('*.json')
                   if (m := self.cache.read(p))}
        candidates = list(self.root.glob('demo-*')) + list(self.root.glob('online-*'))
        for parent in self.root.glob('bc-history1-step*-trials'):
            candidates.extend(parent.glob('online-*'))
        candidates.extend(Path(m['episode_path']).parent for _, m in commits.values() if m.get('episode_path'))
        incoming = self.incoming()
        config = self.cache.read(self.training/'training-config.json')
        split = config.get('split', {})
        partitions = {eid: group for group in ('demo_train','demo_validation','online_train','online_validation')
                      for eid in split.get(group, [])}
        rows, unfinished, aliases = {}, [], []
        for run in sorted({p.resolve() for p in candidates if p.is_dir()}):
            report = self.cache.read(run/'report.json')
            session = self.cache.read(run/'episode/session.json') or self.cache.read(run/'session.json')
            if report.get('purpose', session.get('purpose')) == 'reset':
                continue
            if not report:
                unfinished.append(str(run))
                continue
            if report.get('backend', session.get('backend')) != 'live':
                continue
            eid = session.get('episode_id', run.name)
            if eid in rows:
                aliases.append(dict(id=eid, path=str(run)))
                continue
            marker, commit = commits.get(eid, (None, {}))
            final = commit.get('final', {})
            trial = self.cache.read(run/'trial-metrics.json')
            outcome = final.get('outcome', report.get('outcome', 'unknown'))
            steps = final.get('steps', report.get('steps', 0))
            label_path = self.labels / (eid+'.json')
            label = self.cache.read(label_path)
            # Labels may have a nonstandard filename; normal annotator uses episode_id.
            annotation = 'missing'
            pos_steps = None
            if label:
                if not marker or label.get('commit_sha256') != self.cache.digest(marker):
                    annotation = 'stale'
                elif not label.get('inserted_intervals_complete'):
                    annotation = 'partial'
                else:
                    annotation = 'all_negative' if label.get('no_insertions') else 'positive'
                    pos_steps = sum(x['end']-x['start'] for x in label.get('ranges', []) if x.get('label')=='inserted')
            load = incoming.get(eid, {})
            loading = load.get('status', partitions.get(eid, 'not_seen'))
            changed = bool(load and marker and load.get('commit_sha256') != self.cache.digest(marker))
            if changed:
                loading = 'source_changed'
            complete = bool(commit and report.get('status') == 'passed' and outcome in ('success','failure'))
            rows[eid] = dict(id=eid, path=str(run), mode=report.get('mode', session.get('mode')),
                            status=report.get('status'), outcome=outcome, steps=steps,
                            duration_s=steps/session.get('contract', {}).get('policy_hz', 20),
                            committed=bool(commit), complete=complete,
                            buffers={k:v.get('count',0) for k,v in commit.get('buffers',{}).items()},
                            policy_step=session.get('policy',{}).get('step'),
                            policy_kind=session.get('policy',{}).get('kind'),
                            policy_started=trial.get('started'), autonomous_success=trial.get('autonomous_success'),
                            assisted=trial.get('assisted'), cycle_time_s=trial.get('cycle_time_s'),
                            annotation=annotation, positive_label_steps=pos_steps,
                            negative_label_steps=steps-pos_steps if pos_steps is not None else None,
                            learner=loading, learner_error=load.get('error'),
                            error=report.get('error'), termination_reason=report.get('termination_reason'),
                            reviewed=bool(commit.get('reviews')),
                            date=eid.split('-')[1] if '-' in eid else 'unknown')
        data = sorted(rows.values(), key=lambda r:r['id'].split('-', 1)[-1], reverse=True)
        groups = {}
        for mode in ('demo','online'):
            group = [r for r in data if r['mode']==mode]
            groups[mode] = dict(total=len(group), committed=sum(r['committed'] for r in group),
                complete=sum(r['complete'] for r in group), steps=sum(r['steps'] for r in group),
                outcomes=dict(Counter(r['outcome'] for r in group)),
                committed_outcomes=dict(Counter(r['outcome'] for r in group if r['committed'])),
                status_outcomes=dict(Counter(str(r['status'])+'/'+r['outcome'] for r in group)),
                annotations=dict(Counter(r['annotation'] for r in group if r['complete'])),
                complete_steps=sum(r['steps'] for r in group if r['complete']))
        buffer_totals = {key: dict(episodes=sum(m.get('buffers',{}).get(key,{}).get('count',0)>0 for _,m in commits.values()),
            steps=sum(m.get('buffers',{}).get(key,{}).get('count',0) for _,m in commits.values()))
            for key in ('buffer','demo_buffer','intervention_buffer')}
        daily = []
        for date in sorted({r['date'] for r in data}):
            day = [r for r in data if r['date']==date]
            daily.append(dict(date=date, demo=sum(r['mode']=='demo' for r in day),
                online=sum(r['mode']=='online' for r in day), success=sum(r['outcome']=='success' for r in day),
                failure=sum(r['outcome']=='failure' for r in day), other=sum(r['outcome'] not in ('success','failure') for r in day)))
        trials = [r for r in data if r['policy_started']]
        label_files = list(self.labels.glob('*.json'))
        return dict(root=str(self.root), buffers=str(self.buffers), labels=str(self.labels),
                    rows=data, groups=groups, commits=len(commits), buffer_totals=buffer_totals,
                    daily=daily, unfinished_paths=unfinished, aliases=aliases,
                    orphan_commits=[eid for eid in commits if eid not in rows],
                    label_files=len(label_files), resets=len(list((self.root/'resets').glob('reset-*'))),
                    evaluation=dict(attempts=len(trials), autonomous_success=sum(r['autonomous_success'] is True for r in trials),
                         assisted_success=sum(r['assisted'] is True and r['outcome']=='success' for r in trials)),
                    rules='完整回合=当前replay已提交＋status passed＋outcome success/failure；不等于已验收或已用于训练。')
