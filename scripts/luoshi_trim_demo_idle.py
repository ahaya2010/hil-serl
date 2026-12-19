#!/usr/bin/env python3
"""Exclude long leading waits from training without rewriting recordings or replay."""
import argparse
import fcntl
import json
from pathlib import Path

import numpy as np

from luoshi_env.episodes import file_hash, read_buffers
from luoshi_env.training_ranges import SCHEMA, FILENAME, INTERVAL_FILENAME, load_ranges
from usb_insertion.recording import atomic_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--buffers', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--min-wait-s', type=float, default=10.,
                        help='Review leading waits at least this long; retain 1 s / 20 steps of context')
    args = parser.parse_args()
    if not np.isfinite(args.min_wait_s) or args.min_wait_s < 1:
        parser.error('--min-wait-s must be finite and at least 1')
    with (args.buffers / '.writer.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (args.buffers/INTERVAL_FILENAME).exists():
            raise ValueError('A v2 interval view exists; use luoshi_trim_idle_views.py instead')
        previous = load_ranges(args.buffers)
        entries = dict(previous.get('episodes', {}))
        checked = []
        for marker in sorted((args.buffers / 'commits').glob('*.json')):
            m = json.loads(marker.read_text())
            if m['mode'] != 'demo' or m['final']['outcome'] != 'success':
                continue
            run = Path(m['episode_path']).parent
            if json.loads((run / 'report.json').read_text())['status'] != 'passed':
                continue
            session = json.loads((run / 'episode/session.json').read_text())
            arms = session['contract']['arm_order']
            if len(arms) != 1:
                raise ValueError('Idle review currently requires a single-arm demo')
            eid = m['episode_id']
            rows = read_buffers(args.buffers, episode_ids={eid})['demo_buffer']
            if len(rows) != m['final']['steps'] or any(r['infos']['action_source'] != 'human' for r in rows):
                raise ValueError('Incomplete human demo: ' + eid)
            commands_path = run / 'robots' / arms[0] / 'submitted.json'
            commands = json.loads(commands_path.read_text())[:len(rows)]
            if len(commands) != len(rows):
                raise ValueError('Missing command evidence: ' + eid)
            for i, (row, cmd) in enumerate(zip(rows, commands)):
                if (row['infos']['step'] != i or cmd['sequence'] != i
                        or not np.allclose(row['actions'], cmd['action'], atol=1e-7, rtol=0)):
                    raise ValueError('Command/replay mismatch: ' + eid)
            times = np.array([c['sent_monotonic_ns'] for c in commands], dtype=np.int64)
            if np.any(np.diff(times) <= 0):
                raise ValueError('Command times must increase')
            first = next((i for i, r in enumerate(rows) if np.max(np.abs(r['actions'])) > 1e-4), None)
            if first is None:
                checked.append(dict(episode_id=eid, skipped='no_nonzero_action'))
                continue
            wait = float((times[first] - times[0]) / 1e9)
            # Keep at least one second AND 20 prior frames; never trim internal pauses.
            start = max(0, min(first - 20, int(np.searchsorted(times, times[first] - 1_000_000_000, side='right')) - 1))
            changed = wait >= args.min_wait_s and start > 0
            if changed:
                entry = dict(commit_sha256=file_hash(marker), start_step=start,
                             stop_exclusive=len(rows), first_action_step=first,
                             leading_wait_s=wait, removed_duration_s=float((times[start]-times[0])/1e9),
                             commands_sha256=file_hash(commands_path))
                if eid in entries and entries[eid] != entry:
                    raise ValueError('Existing training range differs; review explicitly: ' + eid)
                entries[eid] = entry
            checked.append(dict(episode_id=eid, original_steps=len(rows), leading_wait_s=wait,
                                excluded_steps=entries.get(eid, {}).get('start_step', 0)))
        document = dict(schema=SCHEMA, rule=dict(min_wait_s=args.min_wait_s, keep_context_s=1,
                        keep_context_steps=20, action_epsilon=1e-4), episodes=entries)
        load_ranges(args.buffers, document)
        report = dict(applied=args.execute, manifest=str((args.buffers/FILENAME).resolve()),
                      checked=checked, view=document, excluded_steps=sum(e['start_step'] for e in entries.values()))
        if args.execute:
            atomic_json(args.buffers/FILENAME, document)
        atomic_json(args.output, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
