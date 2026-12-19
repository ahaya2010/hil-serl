"""Optional force telemetry, independent of policy observations and control.

Active arms reuse their SDK connection; inactive arms get a read-only connection.
Host RPC receipt times are recorded, never claimed to be device synchronization.
"""
from collections import deque
from contextlib import ExitStack
import hashlib
import math
import os
from pathlib import Path
from queue import Full
import signal
import sys
from threading import Event, Thread
import time

import numpy as np

from usb_insertion.recording import atomic_json
from usb_insertion.session_lock import hardware_session

FIELDS = {'joint_torque_measured': 7, 'external_torque_measured': 7,
          'cart_force': 3, 'cart_torque': 3}


def configuration(config, backend):
    spec = config.get('force_telemetry')
    if not spec or not spec.get('enabled', False):
        return None
    hz, age, skew = (float(spec.get(k, v)) for k, v in
                     [('hz', 20), ('max_age_ms', 150), ('max_skew_ms', 75)])
    if not all(math.isfinite(v) and v > 0 for v in (hz, age, skew)) or hz > 50:
        raise ValueError('Invalid force telemetry rate/age/skew')
    arms = spec.get('arms', {})
    if not arms or any(not name.isidentifier() for name in arms):
        raise ValueError('Force telemetry needs named arms')
    resolved = {}
    for name, arm in arms.items():
        if not all(isinstance(arm.get(k), str) and arm[k] for k in ('host_env', 'local_env')):
            raise ValueError('Force telemetry addresses require environment-variable names')
        if name in config['arms'] and any(arm[k] != config['arms'][name][k] for k in ('host_env', 'local_env')):
            raise ValueError('Force telemetry identity differs from controlled arm')
        host, local = os.environ.get(arm['host_env']), os.environ.get(arm['local_env'])
        if backend != 'synthetic' and (not host or not local or host == local):
            raise ValueError('Set force telemetry robot/local address variables')
        resolved[name] = dict(host=host, local=local)
    if backend != 'synthetic':
        hosts = [a['host'] for a in resolved.values()]
        if len(set(hosts)) != len(hosts):
            raise ValueError('Force telemetry arms must have distinct addresses')
        for name, arm in config['arms'].items():
            for other, target in resolved.items():
                if name != other and os.environ.get(arm['host_env']) == target['host']:
                    raise ValueError('Observer address aliases a controlled arm')
    return dict(hz=hz, max_age_ms=age, max_skew_ms=skew, arms=resolved)


def read_sample(sdk, force_control, arm, sequence, synthetic=False):
    row = dict(arm=arm, sequence=sequence, request_monotonic_ns=time.monotonic_ns(),
               device_time=None, timing_basis='host_rpc_receipt', frame='flange',
               units={'joint_torque_measured': 'N*m', 'external_torque_measured': 'N*m',
                      'cart_force': 'N', 'cart_torque': 'N*m'}, synthetic=synthetic)
    try:
        if synthetic:
            values = {key: [0.] * size for key, size in FIELDS.items()}
        else:
            vectors = [sdk.PyTypeVectorDouble() for _ in range(4)]
            ec = {}
            force_control.getEndTorque(sdk.FrameType.flange, *vectors, ec)
            if ec.get('ec') != 0:
                raise RuntimeError('getEndTorque: ' + str(ec))
            # SDK argument order is measured, external, Cartesian TORQUE, FORCE.
            values = dict(zip(('joint_torque_measured', 'external_torque_measured',
                               'cart_torque', 'cart_force'), [list(v.get()) for v in vectors]))
            for key, size in FIELDS.items():
                if len(values[key]) != size or not np.isfinite(values[key]).all():
                    raise ValueError('Invalid force field: ' + key)
        row.update(values, valid=True, error=None)
    except Exception as exc:
        row.update({key: None for key in FIELDS})
        row.update(valid=False, error=f'{type(exc).__name__}: {exc}')
    row['received_monotonic_ns'] = time.monotonic_ns()
    row['rpc_duration_ms'] = (row['received_monotonic_ns'] - row['request_monotonic_ns']) / 1e6
    return row


class ForceSampler:
    """Non-RT RPC thread. No force-control activation, zeroing, or power writes."""
    def __init__(self, root, arm, sdk, robot, channel, spec, cutoff=None, disk_queue=None, disk_failure=None):
        self.disk_queue, self.disk_failure, self.root = disk_queue, disk_failure, root
        self.directory = Path(root) / 'force_telemetry' / arm
        self.directory.mkdir(parents=True, exist_ok=True)
        self.arm, self.sdk, self.channel, self.spec, self.cutoff = arm, sdk, channel, spec, cutoff
        self.fc = None if robot is None else robot.forceControl()
        self.stop = Event()
        self.rows, self.dropped = [], 0
        self.thread = Thread(target=self._run, name='force-' + arm, daemon=True)

    def start(self):
        self.thread.start()
        return self

    def _run(self):
        while not self.stop.is_set():
            row = read_sample(self.sdk, self.fc, self.arm, len(self.rows), self.sdk is None)
            if self.cutoff is not None and self.cutoff.value and row['received_monotonic_ns'] > self.cutoff.value:
                break
            self.rows.append(row)
            try:
                self.channel.put_nowait(dict(kind='force', source=self.arm, payload=row))
            except Full:
                self.dropped += 1
            self.stop.wait(max(0., 1 / self.spec['hz'] - row['rpc_duration_ms'] / 1000))

    def close(self):
        self.stop.set()
        self.thread.join(timeout=2)
        closed = not self.thread.is_alive()
        rows = list(self.rows)
        if self.cutoff is not None and self.cutoff.value:
            rows = [r for r in rows if r['received_monotonic_ns'] <= self.cutoff.value]
        def save(name, value):
            if self.disk_queue is None:
                atomic_json(self.directory / name, value)
            else:
                from .async_recording import send
                send(self.disk_queue, self.disk_failure, self.root, 'json',
                     path=f'force_telemetry/{self.arm}/{name}', value=value)
        save('samples.json', rows)
        report = dict(status='passed' if closed and rows and all(r['valid'] for r in rows)
                      and not self.dropped else 'incomplete', samples=len(rows),
                      invalid_samples=sum(not r['valid'] for r in rows),
                      publication_drops=self.dropped, thread_stopped=closed,
                      max_rpc_duration_ms=max((r['rpc_duration_ms'] for r in rows), default=None),
                      requested_hz=self.spec['hz'])
        save('report.json', report)
        return report


class ForceTimeline:
    def __init__(self, spec):
        self.spec = spec
        self.history = {arm: deque(maxlen=256) for arm in spec['arms']} if spec else {}

    def append(self, arm, row, received_ns):
        if arm not in self.history or row['arm'] != arm:
            raise ValueError('Unexpected force telemetry arm')
        self.history[arm].append(dict(row, parent_received_monotonic_ns=received_ns))

    def select(self, cutoff):
        if not self.spec:
            return None
        arms = {}
        for arm, rows in self.history.items():
            causal = [r for r in rows if r['received_monotonic_ns'] <= r['parent_received_monotonic_ns'] <= cutoff]
            if not causal:
                arms[arm] = dict(valid=False, error='no_causal_sample', sample=None, age_ms=None)
                continue
            row = causal[-1]
            age = (cutoff - row['received_monotonic_ns']) / 1e6
            slow = row['rpc_duration_ms'] > self.spec['max_age_ms']
            valid = row['valid'] and age <= self.spec['max_age_ms'] and not slow
            arms[arm] = dict(valid=valid, sample=row, age_ms=age,
                             error=row['error'] if not row['valid'] else 'slow_rpc' if slow
                             else None if valid else 'stale')
        stamps = [v['sample']['received_monotonic_ns'] for v in arms.values() if v['sample'] is not None]
        skew = (max(stamps) - min(stamps)) / 1e6 if len(stamps) == len(arms) else None
        return dict(cutoff_monotonic_ns=cutoff, arms=arms, receipt_skew_ms=skew,
                    valid=all(v['valid'] for v in arms.values()) and skew is not None
                    and skew <= self.spec['max_skew_ms'], hardware_synchronized=False)


def observer_process(root, backend, sdk_root, arm, address, channel, stop, spec, cutoff):
    """Connect/read/disconnect only, for an arm absent from the control contract."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    robot = sampler = None
    connected = False
    error = None
    directory = Path(root) / 'force_telemetry' / arm
    directory.mkdir(parents=True, exist_ok=True)
    os.chdir(directory)
    try:
        with ExitStack() as leases:
            sdk = None
            if backend != 'synthetic':
                token = hashlib.sha256(address['host'].encode()).hexdigest()[:24]
                leases.enter_context(hardware_session(Path('/tmp') / ('luoshi-capture-' + token + '.lock')))
                sys.path.insert(0, sdk_root)
                from Release.linux import xCoreSDK_python as sdk
                robot = sdk.ArRobot()
                robot.connectToRobot(address['host'], address['local'])
                connected = True
            try:
                sampler = ForceSampler(root, arm, sdk, robot, channel, spec, cutoff).start()
                stop.wait()
            finally:
                report = sampler.close() if sampler else None
                if connected and (report is None or report['thread_stopped']):
                    ec = {}
                    robot.disconnectFromRobot(ec)
                    if ec.get('ec') != 0:
                        raise RuntimeError('Observer disconnect: ' + str(ec))
                elif connected:
                    raise RuntimeError('Observer read has not stopped; process teardown required')
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
    finally:
        atomic_json(directory / 'observer.json', dict(error=error, read_only=True))
        # Auxiliary failures must not stop primary robot collection.
        channel.put(dict(kind='force_done', source=arm, error=error))
