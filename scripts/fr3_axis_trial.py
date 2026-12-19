#!/usr/bin/env python3
"""Finite six-direction 50 mm trial with streamed joint state records; no retries."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import time
from queue import Empty, Queue

import numpy as np
from scipy.spatial.transform import Rotation

from usb_insertion.sources import NativeBridge, Worker, native_environment
from usb_insertion.timing import SensorBuffer

ROOT = Path(__file__).resolve().parents[1]
FIELDS = {'q': 7, 'dq': 7, 'q_d': 7, 'dq_d': 7, 'ddq_d': 7,
          'tau_J': 7, 'tau_J_d': 7, 'tau_ext_hat_filtered': 7,
          'O_T_EE': 16, 'O_dP_EE': 6, 'K_F_ext_hat_K': 6}


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def waypoints(start):
    result = []
    for axis, name in enumerate('XYZ'):
        for sign in (1, -1):
            goal = start.copy()
            goal[axis, 3] += sign*.05
            label = ('+' if sign > 0 else '-')+name
            result += [(label, axis, goal), (label+' return', axis, start.copy())]
    return result


def action_to_goal(pose, goal):
    error = goal[:3, 3]-pose[:3, 3]
    angle = Rotation.from_matrix(goal[:3, :3]@pose[:3, :3].T).as_rotvec()
    velocity = 1.5*error
    velocity *= min(1., .003/max(np.linalg.norm(velocity), 1e-12))
    omega = 1.5*angle
    omega *= min(1., .005/max(np.linalg.norm(omega), 1e-12))
    return np.r_[velocity/.005, omega/.005], np.linalg.norm(error), np.linalg.norm(angle)


class StateLog(SensorBuffer):
    def __init__(self, directory):
        super().__init__(64)
        self.phase = 'startup'
        self.count = 0
        self.raw = (directory/'states.jsonl').open('x', buffering=1)
        self.table = (directory/'joint_states.csv').open('x', newline='', buffering=1)
        self.csv = csv.writer(self.table)
        self.csv.writerow(['host_received_monotonic_ns', 'robot_time_ms', 'phase',
                           'robot_mode', 'has_errors']+
                          [f'{key}_{i+1}' for key, size in FIELDS.items() for i in range(size)])
        self.pending = Queue(maxsize=4096)
        self.writer = Worker(self._write, 'axis-state-writer')

    def append(self, sample):
        # Publish feedback before any serialization or filesystem operation.
        super().append(sample)
        self.writer.check()
        self.pending.put_nowait((sample, self.phase, time.monotonic_ns()))

    def _write(self, stop):
        while not stop.is_set() or not self.pending.empty():
            try:
                item = self.pending.get(timeout=.05)
            except Empty:
                continue
            self._write_sample(*item)
            self.pending.task_done()

    def _write_sample(self, sample, phase, published_ns):
        state = sample.data
        self.raw.write(json.dumps(dict(phase=phase, state_published_monotonic_ns=published_ns,
                                      logger_monotonic_ns=time.monotonic_ns(), **state), allow_nan=False)+'\n')
        self.csv.writerow([sample.received_ns, state['robot_time_ms'], phase,
                           state['robot_mode'], state['has_errors']]+
                          [v for key in FIELDS for v in state[key]])
        self.count += 1

    def close(self):
        self.writer.close()
        for stream in (self.raw, self.table):
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
        if self.writer.error:
            raise self.writer.error


def run(directory):
    native = ROOT/'runs/fr3_usb_insert/native'
    env = native_environment(ROOT/'runs/fr3_usb_insert')
    before = json.loads((directory/'before.json').read_text())
    start = np.array(before['O_T_EE']).reshape(4, 4, order='F')
    check = subprocess.run([str(native/'fr3_axis_plan'), str(directory/'limits.json')],
                           env=env, capture_output=True, text=True, timeout=30)
    (directory/'kinematic-check.txt').write_text(check.stdout+check.stderr)
    if check.returncode:
        raise RuntimeError('Read-only kinematic plan rejected: '+check.stderr)
    save(directory/'waypoints.json', [dict(name=n, axis=a, pose=p.flatten(order='F').tolist())
                                     for n, a, p in waypoints(start)])
    buffer = StateLog(directory)
    commands = (directory/'commands.jsonl').open('x', buffering=1)
    bridge = None
    completed, error, sequence = [], None, 0
    try:
        bridge = NativeBridge(buffer, native/'fr3_usb_bridge', directory/'native.log',
                              env, directory/'limits.json')
        deadline = time.monotonic()+10
        while not buffer.snapshot(time.monotonic_ns()).get('robot'):
            bridge.worker.check()
            if time.monotonic()>deadline:
                raise TimeoutError('No initial state')
            time.sleep(.005)
        first = buffer.snapshot(time.monotonic_ns())['robot'][-1].data
        if np.linalg.norm(np.array(first['O_T_EE'][12:15])-start[:3, 3])>.0005:
            raise RuntimeError('Pose moved since finite plan; refusing execution')
        due = time.monotonic()
        for label, axis, goal in waypoints(start):
            buffer.phase = label
            print(f'START {label}: 50 mm endpoint / fixed orientation', flush=True)
            deadline = time.monotonic()+45
            settled_since = None
            next_status = time.monotonic()+5
            while True:
                time.sleep(max(0, due-time.monotonic()))
                now = time.monotonic()
                due = now+.05
                bridge.worker.check()
                buffer.writer.check()
                sample = buffer.snapshot(time.monotonic_ns())['robot'][-1]
                if time.monotonic_ns()-sample.received_ns>40_000_000:
                    # A scheduler pause after snapshot must not turn a superseded
                    # sample into a false stale decision. Re-read once, without waiting.
                    sample = buffer.snapshot(time.monotonic_ns())['robot'][-1]
                    decision_ns = time.monotonic_ns()
                    if decision_ns-sample.received_ns>40_000_000:
                        save(directory/'timing-fault.json', dict(decision_monotonic_ns=decision_ns,
                             selected_sample=sample.metadata(), state_age_ms=(decision_ns-sample.received_ns)/1e6,
                             logger_pending=buffer.pending.qsize()))
                        raise RuntimeError('Stale robot state')
                state = sample.data
                pose = np.array(state['O_T_EE']).reshape(4, 4, order='F')
                delta = pose[:3, 3]-start[:3, 3]
                if np.linalg.norm(np.delete(delta, axis))>.002:
                    raise RuntimeError('More than 2 mm cross-axis deviation')
                action, distance, angle = action_to_goal(pose, goal)
                if angle>.02:
                    raise RuntimeError('Orientation deviation exceeds 0.02 rad')
                settled = distance<.0004 and angle<.003 and np.max(np.abs(state['dq']))<.003
                if settled:
                    action[:] = 0
                    settled_since = settled_since or now
                else:
                    settled_since = None
                request = bridge.command(sequence, action, not settled)
                ack = bridge.acknowledgement(sequence)
                if ack['accepted_sequence'] != sequence:
                    raise RuntimeError('Mismatched acknowledgement')
                commands.write(json.dumps(dict(phase=label, request=request, ack=ack))+'\n')
                sequence += 1
                if ack.get('workspace_limited'):
                    raise RuntimeError('Finite target blocked by workspace guard')
                if now>=next_status:
                    print(f'{label}: displacement {np.round(delta*1000, 2).tolist()} mm, remaining {distance*1000:.2f} mm', flush=True)
                    next_status = now+5
                if settled_since is not None and now-settled_since>=.5:
                    result = dict(name=label, displacement_mm=(delta*1000).tolist(),
                                  error_mm=distance*1000, state=state)
                    completed.append(result)
                    save(directory/'completed.json', completed)
                    print(f'DONE {label}: {np.round(delta*1000, 3).tolist()} mm', flush=True)
                    break
                if now>deadline:
                    raise TimeoutError('Waypoint did not settle within 45 seconds')
    except (Exception, KeyboardInterrupt) as exc:
        error = f'{type(exc).__name__}: {exc}'
    finally:
        if bridge:
            try:
                bridge.close()
            except Exception as exc:
                error = error or str(exc)
        try:
            buffer.close()
        except Exception as exc:
            error = error or f'State writer shutdown failed: {exc}'
        commands.close()
    after = subprocess.run([str(native/'fr3_usb_bridge'), '--inspect'], env=env,
                           capture_output=True, text=True, timeout=12)
    if after.returncode == 0:
        final = json.loads(after.stdout)
        save(directory/'after.json', final)
        if final['robot_mode'] != 1 or final['has_errors']:
            error = error or 'Final robot state is not error-free Idle'
    else:
        error = error or 'Final read failed'
    report = dict(ok=error is None and len(completed)==12, completed_legs=len(completed),
                  planned_legs=12, samples=buffer.count, error=error, directory=str(directory))
    save(directory/'report.json', report)
    print(json.dumps(report, indent=2), flush=True)
    return 0 if report['ok'] else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if not args.execute:
        parser.error('Explicit --execute required')
    raise SystemExit(run(args.directory))
