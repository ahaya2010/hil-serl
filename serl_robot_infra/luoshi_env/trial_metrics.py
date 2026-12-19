"""Software-timed deployment evaluation; independent of robot control and rewards."""
import statistics

SCHEMA = 'luoshi-trial-metrics-v1'
PHASE_KEYS = {'c': 'first_contact', 'i': 'insertion_start'}


class TrialRecorder:
    """Buffer sparse events in memory; never add per-frame disk IO to control."""

    def __init__(self):
        self.events = []
        self.started = False
        self.source = None
        self.marked = set()
        self.human_steps = self.hold_steps = self.policy_steps = 0
        self.retreat_used = False

    def submit(self, control, timestamp_ns, step):
        source = control['source']
        if not self.started and source == 'policy':
            self.started = True
            self.events.append(dict(event='policy_start', monotonic_ns=timestamp_ns, step=step))
        if not self.started:
            return
        if source != self.source:
            self.events.append(dict(event='ownership', source=source,
                                    monotonic_ns=timestamp_ns, step=step))
            self.source = source
        self.policy_steps += int(source == 'policy')
        self.human_steps += int(source == 'human')
        self.hold_steps += int(source == 'hold')
        self.retreat_used |= bool(control.get('retreat'))

    def mark(self, keys, timestamp_ns, step):
        notices = []
        for key in keys:
            if key not in PHASE_KEYS:
                continue
            event = PHASE_KEYS[key]
            if not self.started:
                notices.append('阶段标记未保存：尚未开始策略。')
            elif event in self.marked:
                notices.append('阶段标记已存在，保留首次时间：'+event)
            elif event == 'insertion_start' and 'first_contact' not in self.marked:
                notices.append('先按 c 标记首次接触，再按 i 标记开始插入。')
            else:
                self.events.append(dict(event=event, monotonic_ns=timestamp_ns, step=step))
                self.marked.add(event)
                notices.append('评测阶段已记录：'+event)
        return notices

    def finish(self, result, session, end_ns):
        times = {e['event']: e['monotonic_ns'] for e in self.events if e['event'] != 'ownership'}
        start = times.get('policy_start')
        valid_success = self.started and result['status'] == 'passed' and result['outcome'] == 'success'
        assisted = bool(self.human_steps or self.hold_steps or self.retreat_used)
        def duration(a, b):
            return (b-a)/1e9 if a is not None and b is not None and b >= a else None
        contact, insertion = times.get('first_contact'), times.get('insertion_start')
        return dict(schema=SCHEMA, episode_id=session['episode_id'], backend=session['backend'],
                    contract_sha256=session['contract_sha256'], policy=session['policy'],
                    started=self.started, status=result['status'], outcome=result['outcome'],
                    termination_reason=result.get('termination_reason'), termination_key=result.get('termination_key'),
                    success=bool(valid_success), autonomous_success=bool(valid_success and not assisted),
                    assisted=assisted, human_steps=self.human_steps, hold_steps=self.hold_steps,
                    policy_steps=self.policy_steps, retreat_used=self.retreat_used,
                    attempt_duration_s=duration(start, end_ns),
                    cycle_time_s=duration(start, end_ns) if valid_success else None,
                    phase_seconds=dict(alignment=duration(start, contact),
                                       contact=duration(contact, insertion),
                                       insertion=duration(insertion, end_ns) if valid_success else None),
                    events=self.events, end_monotonic_ns=end_ns,
                    timing_basis='host monotonic; first policy command submitted to operator outcome key; no cleanup/reset',
                    success_basis='manual outcome or explicitly configured visual reward; not electrical verification')


def time_summary(values):
    values = [v for v in values if v is not None]
    return dict(n=len(values), mean_s=statistics.mean(values) if values else None,
                median_s=statistics.median(values) if values else None,
                min_s=min(values) if values else None, max_s=max(values) if values else None)


def summarize(trials):
    """All attempted trials stay in denominator, including interrupted/errors."""
    attempted = [t for t in trials if t['started']]
    successes = [t for t in attempted if t['success']]
    autonomous = [t for t in attempted if t['autonomous_success']]
    n = len(attempted)
    return dict(schema=SCHEMA, completed_records=len(trials), attempts=n,
                not_started=len(trials)-n, successes=len(successes),
                autonomous_successes=len(autonomous),
                assisted_attempts=sum(t['assisted'] for t in attempted),
                success_rate_percent=100*len(successes)/n if n else None,
                autonomous_success_rate_percent=100*len(autonomous)/n if n else None,
                failed_or_unfinished_attempts=n-len(successes),
                cycle_time_successes=time_summary([t['cycle_time_s'] for t in successes]),
                cycle_time_autonomous_successes=time_summary([t['cycle_time_s'] for t in autonomous]),
                attempt_duration_all=time_summary([t['attempt_duration_s'] for t in attempted]),
                phase_seconds_successes={k: time_summary([t['phase_seconds'][k] for t in successes])
                                         for k in ('alignment', 'contact', 'insertion')},
                failure_recovery=time_summary([t.get('failure_recovery_s') for t in attempted]),
                denominator_rule='All first-policy-started attempts, including x/q/timeouts/runtime failures; pre-policy startup failures excluded')
