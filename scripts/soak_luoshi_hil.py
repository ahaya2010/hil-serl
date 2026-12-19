#!/usr/bin/env python3
"""Sustained 20 Hz synthetic journal/takeover/paired-buffer acceptance.

This opens no devices and trains no policy. Synthetic images do not reproduce
the bandwidth or timing of real cameras; physical acquisition needs its own run.
"""

import argparse
import json
from pathlib import Path
import resource
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / name) for name in ('serl_robot_infra', 'serl_launcher', 'examples')]

import numpy as np

from luoshi_env.contract import ARMS, contract, digest, load_config
from luoshi_env.data import buffer_routes, episode_transitions
from luoshi_env.env import DualHILEnv
from luoshi_env.replay import audit_buffers, commit_buffers
from usb_insertion.recording import atomic_json


class SoakOperator:
    def __init__(self, env, episode_steps):
        self.env, self.episode_steps, self.episodes = env, episode_steps, 0

    def poll(self):
        env = self.env
        if not env.running:
            return ['s']
        env.backend.mouse_action[:] = 0
        env.backend.buttons = {arm: (0, 0) for arm in ARMS}
        phase = env.steps % 40
        if 11 <= phase < 19:
            env.backend.mouse_action[0] = .2 * np.sin(phase)
            env.backend.buttons['left'] = (0, 1)
        if env.steps == self.episode_steps - 1:
            self.episodes += 1
            return ['y' if self.episodes % 2 else 'f']
        return {0: ['p'], 10: ['t'], 20: ['p'], 25: ['2'], 26: ['p'],
                30: ['t'], 35: ['p'], 38: ['1'], 39: ['p']}.get(phase, [])

    def close(self):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seconds', type=float, default=1800,
                        help='Minimum time actively stepping, excluding inter-episode disk work')
    args = parser.parse_args()
    if not np.isfinite(args.seconds) or args.seconds <= 0:
        parser.error('--seconds must be positive and finite')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    config = load_config(ROOT / 'configs/luoshi_dual_hil/synthetic.json')
    config.update(output_dir=str(output / 'episodes'), max_episode_seconds=30)
    atomic_json(output / 'config.json', config)
    env = DualHILEnv(config, mode='online')
    env.keys = SoakOperator(env, min(200, max(8, int(args.seconds * 20))))
    intervals, dispatch = [], []
    count = corrections = episodes = takeovers = queue_high_water = 0
    started = time.monotonic()
    report = dict(status='running', synthetic=True, hardware_opened=False,
                  scope='20 Hz synthetic environment, journal, takeover and paired replay; no network/training/raw cameras',
                  requested_active_seconds=args.seconds, contract_sha256=digest(contract(config)))

    def save():
        report.update(wall_seconds=time.monotonic() - started,
                      active_seconds=sum(intervals) / 1000, transitions=count,
                      correction_transitions=corrections, episodes=episodes,
                      takeovers=takeovers, writer_queue_high_water=queue_high_water,
                      peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
        if intervals:
            report['interval_ms'] = dict(zip(('min', 'p50', 'p95', 'p99', 'max'),
                np.percentile(intervals, [0, 50, 95, 99, 100]).tolist()))
            report['dispatch_ms'] = dict(zip(('p50', 'p95', 'p99', 'max'),
                np.percentile(dispatch, [50, 95, 99, 100]).tolist()))
        atomic_json(output / 'report.json', report)

    try:
        while sum(intervals) / 1000 < args.seconds:
            env.reset()
            while env.running:
                before = env.meta['timing']['decision_monotonic_ns']
                action = np.zeros(12, np.float32)
                action[[0, 7]] = .1 * np.sin(env.steps * np.pi / 10)
                env.step(action)
                after = env.meta['timing']['decision_monotonic_ns']
                intervals.append((after - before) / 1e6)
                queue_high_water = max(queue_high_water, env.journal.queue.qsize())
            _, _, rows = episode_transitions(env.last_episode, allow_synthetic=True)
            # Audit on-disk command latency, then publish both buffers together.
            from usb_insertion.recording import read_steps
            for _, meta in read_steps(env.last_episode, array_keys=[]):
                cmd = meta['command']
                dispatch.append((cmd['accepted_monotonic_ns'] - cmd['sent_monotonic_ns']) / 1e6)
            human = [buffer_routes(row)[1] for row in rows if row['infos']['action_source'] == 'human']
            count += len(rows)
            corrections += len(human)
            takeovers += env.controller.takeover_id
            commit_buffers(output / 'replay', dict(online=rows, demo=human, step=count - 1))
            episodes += 1
            save()
            print(json.dumps({key: report[key] for key in ('active_seconds', 'episodes', 'transitions',
                  'correction_transitions', 'takeovers', 'interval_ms')}), flush=True)
        audit = audit_buffers(output / 'replay')
        if (audit['online_transitions'] != count or audit['correction_transitions'] != corrections
                or audit['ignored_uncommitted_files']):
            raise AssertionError('Durable replay counts differ from raw episodes')
        report.update(status='passed', buffer_audit=audit)
    except BaseException as error:
        report.update(status='failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        try:
            env.close()
        except BaseException as error:
            report.update(status='failed', cleanup_error=f'{type(error).__name__}: {error}')
            raise
        finally:
            save()
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
