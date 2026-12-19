"""Batch-scoped robot ownership; episode boundaries park, batch exit powers off.

The receiver thread drains feedback only. It never refreshes the active-motion
watchdog. Between episodes the child holds its last target while continuing its
feedback/RT watchdogs and checking that the owning parent is alive.
"""
from collections import deque
from contextlib import ExitStack
import hashlib
import multiprocessing as mp
from pathlib import Path
from queue import Empty
from threading import Event, Lock, Thread
import time

from usb_insertion.session_lock import hardware_session
from .async_recording import DiskWriter
from .workers import robot_process


class PersistentCapture:
    def __init__(self, root):
        self.root = Path(root)
        self.disk = DiskWriter(self.root / 'disk')
        self.context = mp.get_context('spawn')
        self.channel = self.context.Queue(2048)
        self.stop = self.context.Event()
        self.heartbeat = self.context.Value('d', time.monotonic())
        self.cutoff = self.context.Value('q', 0)
        self.commands, self.processes, self.signatures = {}, {}, {}
        self.events = deque(maxlen=1024)
        self.lock = Lock()
        self.done = Event()
        self.error = None
        self.cleanup_reports = {}
        self.ownership = ExitStack()
        self.operator_owned = False
        self.receiver = Thread(target=self._receive, name='persistent-robot-feedback', daemon=True)
        self.receiver.start()

    def acquire_operator(self, backend):
        if backend != 'synthetic' and not self.operator_owned:
            token = hashlib.sha256(b'spacemouse').hexdigest()[:24]
            self.ownership.enter_context(hardware_session(Path('/tmp') / ('luoshi-capture-' + token + '.lock')))
            self.operator_owned = True

    def _receive(self):
        while not self.done.is_set():
            try:
                event = self.channel.get(timeout=.05)
            except Empty:
                continue
            if event.get('kind') == 'done':
                self.cleanup_reports[event['source']] = event
            if event.get('error'):
                self.error = f"{event.get('source')}: {event['error']}"
                self.stop.set()
            with self.lock:
                self.events.append(event)

    def check(self):
        self.disk.check()
        if self.error or self.stop.is_set():
            raise RuntimeError(self.error or 'Persistent robot requested stop')
        for name, process in self.processes.items():
            if not process.is_alive():
                raise RuntimeError('Persistent robot exited: ' + name)

    def drain(self):
        self.check()
        self.heartbeat.value = time.monotonic()
        with self.lock:
            events = list(self.events)
            self.events.clear()
        return events

    def begin(self, args, arms, force_spec):
        self.check()
        self.cutoff.value = 0
        if force_spec and set(force_spec['arms']) - set(arms):
            raise ValueError('Persistent collection currently requires telemetry on controlled arms only')
        with self.lock:
            self.events.clear()
        for arm, spec in arms.items():
            signature = (args.backend, str(args.sdk_root), spec['host'], spec['local'], spec.get('payload'))
            if arm in self.processes:
                if signature != self.signatures[arm]:
                    raise ValueError('Robot deployment changed during a persistent batch')
            else:
                self.signatures[arm] = signature
                self.commands[arm] = self.context.Queue(4)
                workspace = self.root / 'hardware' / arm
                workspace.mkdir(parents=True)
                # Runtime reset settings are shared across task/reset episodes.
                process = self.context.Process(target=robot_process,
                    args=(str(workspace), args.backend, str(args.sdk_root.resolve()), spec['host'], spec['local'],
                          True, None, self.channel, self.commands[arm], self.stop, self.heartbeat),
                    kwargs=dict(settings=spec['settings'], source='robot:' + arm, arm_id=arm,
                        mouse_enabled=False, gripper_config=spec['gripper'] if args.backend != 'synthetic' else None,
                        payload_reference=spec.get('payload') if args.backend != 'synthetic' else None,
                        recording_cutoff=self.cutoff, persistent=True,
                        disk_queue=self.disk.queue, disk_failure=self.disk.failure))
                process.start()
                self.processes[arm] = process
            self.commands[arm].put_nowait(dict(lifecycle='begin', root=str(args.output.resolve()), force_spec=force_spec, settings=spec['settings']))
        began, feedback = set(), []
        deadline = time.monotonic() + 30
        while began != {'robot:' + arm for arm in arms}:
            for event in self.drain():
                if event['kind'] == 'begun':
                    began.add(event['source'])
                elif event['kind'] in ('robot', 'force'):
                    feedback.append(event)
            if time.monotonic() > deadline:
                raise RuntimeError('Persistent robot begin timed out')
            time.sleep(.002)
        return feedback

    def park(self, cutoff):
        self.cutoff.value = cutoff
        for queue in self.commands.values():
            queue.put_nowait(dict(lifecycle='park'))
        reports = {}
        deadline = time.monotonic() + 5
        while len(reports) != len(self.processes):
            for event in self.drain():
                if event['kind'] == 'parked':
                    reports[event['source']] = event
            if time.monotonic() > deadline:
                raise RuntimeError('Stationary park acknowledgement timed out')
            time.sleep(.002)
        return reports

    def close(self):
        # Hardware shutdown must precede waiting for disk/ compression.
        self.stop.set()
        try:
            for name, process in self.processes.items():
                process.join(timeout=20)
                if process.is_alive():
                    raise RuntimeError(f'Robot cleanup unconfirmed: {name}, PID {process.pid}; lock retained by child')
            deadline = time.monotonic() + 1
            while len(self.cleanup_reports) < len(self.processes) and time.monotonic() < deadline:
                time.sleep(.01)
            if any(not self.cleanup_reports.get('robot:' + arm, {}).get('cleanup_confirmed')
                   for arm in self.processes):
                raise RuntimeError('Persistent robot cleanup not confirmed; see ' + str(self.root / 'hardware'))
            if self.error:
                print('整批设备退出信息：' + self.error, flush=True)
        finally:
            self.done.set()
            self.receiver.join(timeout=1)
            self.ownership.close()
            self.disk.close()
