"""Terminal controls and separate-process Franka Hand I/O for teleoperation."""

from collections import deque
import json
import os
from pathlib import Path
import select
import socket
import subprocess
import sys
import termios
from threading import Condition, Event
import time
import tty

from .sources import Worker, backend_error


class GripperIntent:
    """One explicit c/o request, bounded wait for two fresh settled hold ACKs.

    No background or autonomous grasp: cancellation/expiry consumes the request,
    and repeated keys cannot keep extending its lifetime. The caller suppresses
    arm motion while pending and after dispatch, until a new operator enable.
    """

    def __init__(self, events, timeout_s=3.):
        self.events = events
        self.timeout_ns = int(timeout_s * 1e9)
        self.pending = None
        self.settled_samples = 0
        self.last_feedback_ns = 0

    def event(self, status, now_ns, operation=None, **details):
        row = dict(status=status, host_monotonic_ns=now_ns,
                   operation=operation or (self.pending or {}).get('operation'), **details)
        self.events.append(row)
        return row

    def request(self, operation, now_ns, busy=False):
        if operation not in ('open', 'close'):
            raise ValueError('Invalid gripper intent')
        if busy:
            return self.event('rejected', now_ns, operation, reason='gripper_busy')
        if self.pending and self.pending['operation'] == operation:
            return self.event('duplicate', now_ns, operation, reason='already_waiting')
        if self.pending:
            self.cancel(now_ns, 'superseded_by_new_request')
        self.pending = dict(operation=operation, requested_ns=now_ns,
                            deadline_ns=now_ns+self.timeout_ns)
        self.settled_samples = 0
        self.last_feedback_ns = 0
        return self.event('waiting_for_arm', now_ns)

    def cancel(self, now_ns, reason):
        if self.pending:
            row = self.event('cancelled', now_ns, reason=reason)
            self.pending = None
            self.settled_samples = 0
            return row

    def observe_hold(self, *, feedback_ns, settled, max_joint_speed, disabled_zero_command):
        if not self.pending:
            return
        fresh = feedback_ns > max(self.last_feedback_ns, self.pending['requested_ns'])
        if fresh:
            self.last_feedback_ns = feedback_ns
            stationary = settled and max_joint_speed < .01 and disabled_zero_command
            self.settled_samples = self.settled_samples+1 if stationary else 0
        else:
            self.settled_samples = 0

    def take_ready(self, now_ns, *, settled, max_joint_speed, busy):
        if not self.pending:
            return None
        if now_ns >= self.pending['deadline_ns']:
            self.cancel(now_ns, 'arm_settle_timeout')
            return None
        if (self.settled_samples >= 2 and settled and max_joint_speed < .01 and not busy):
            operation = self.pending['operation']
            self.event('dispatch', now_ns)
            self.pending = None
            return operation
        return None


class Keyboard:
    def __init__(self, required=False):
        self.fd = sys.stdin.fileno() if sys.stdin.isatty() else None
        self.saved = None
        if self.fd is None:
            if required:
                raise ValueError("Gripper controls need an interactive terminal; use --no-gripper for headless runs")
            return
        self.saved = termios.tcgetattr(self.fd)
        tty.setcbreak(self.fd)  # Preserve Ctrl-C/ISIG.

    def poll(self):
        if self.fd is not None and select.select([self.fd], [], [], 0)[0]:
            return os.read(self.fd, 64).decode(errors="ignore").lower()
        return ""

    def close(self):
        if self.saved is not None:
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self.saved)
            self.saved = None


class GripperBridge:
    """Queue one-shot commands; receive ACKs without blocking arm heartbeats."""

    ACK_TIMEOUT_NS = 500_000_000

    def __init__(self, binary, config, output, environment):
        self.condition = Condition()
        self.history = deque(maxlen=64)
        self.requests, self.operations = {}, {}
        self.outgoing, self.ready_acks = deque(), deque()
        self.closing = Event()
        self.last_result = None
        self.sequence = 0
        self.socket, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        self.socket.settimeout(.02)
        self.log_path = Path(output) / "gripper.log"
        self.log = self.log_path.open("x")
        try:
            self.process = subprocess.Popen(
                [str(Path(binary).resolve()), "--gripper", str(child.fileno()), str(Path(config).resolve())],
                pass_fds=(child.fileno(),), env=environment, stdout=self.log, stderr=self.log)
        except BaseException:
            self.log.close()
            self.socket.close()
            raise
        finally:
            child.close()

        def receive(stop):
            heartbeat = 0
            with (Path(output) / "gripper-events.jsonl").open("x") as events:
                while not stop.is_set():
                    with self.condition:
                        outgoing = list(self.outgoing)
                        self.outgoing.clear()
                    for sequence in outgoing:
                        if self.closing.is_set():
                            break
                        with self.condition:
                            request = self.requests[sequence]
                        if time.monotonic_ns()-request['submitted_monotonic_ns'] > 200_000_000:
                            raise TimeoutError('Unsent gripper request expired; not dispatched')
                        sent = self._send(request['command'], sequence=sequence,
                                          submitted_monotonic_ns=request['submitted_monotonic_ns'])
                        with self.condition:
                            self.requests[sequence] = sent
                        events.write(json.dumps(dict(type='gripper_request', **sent))+'\n')
                        events.flush()
                    if not self.closing.is_set() and time.monotonic() >= heartbeat:
                        self._send("heartbeat")
                        heartbeat = time.monotonic() + .1
                    try:
                        packet = self.socket.recv(65536)
                    except socket.timeout:
                        if self.process.poll() is not None:
                            raise backend_error(self.log_path, "Gripper backend exited")
                        continue
                    except OSError as error:
                        if stop.is_set() or self.closing.is_set():
                            return
                        raise backend_error(self.log_path, str(error)) from error
                    if not packet:
                        if self.closing.is_set():
                            return
                        raise backend_error(self.log_path, "Gripper backend disconnected")
                    value = json.loads(packet)
                    value['ipc_received_ns'] = time.monotonic_ns()
                    with self.condition:
                        if value["type"] == "gripper_state":
                            if self.history and value["received_ns"] <= self.history[-1]["received_ns"]:
                                raise ValueError("Non-increasing gripper feedback timestamp")
                            self.history.append({**value, "last_result": self.last_result})
                        elif value["type"] == "gripper_ack":
                            request = self.requests.pop(value['sequence'], None)
                            if request is None or request['command'] != value['command']:
                                raise ValueError('Unmatched gripper acknowledgement')
                            value = dict(request, **value)
                            value['ack_latency_ms'] = (value['ipc_received_ns']-request['sent_monotonic_ns'])/1e6
                            self.ready_acks.append(value)
                            if not value['accepted']:
                                self.operations.pop(value['sequence'], None)
                        elif value["type"] == "gripper_result":
                            self.last_result = value
                            self.operations.pop(value['sequence'], None)
                        else:
                            raise ValueError("Unexpected gripper packet")
                        self.condition.notify_all()
                    if value["type"] != "gripper_state":
                        events.write(json.dumps(value) + "\n")
                        events.flush()
        self.worker = Worker(receive, "gripper-receiver")

    def _send(self, command, **fields):
        request = dict(command=command, sent_monotonic_ns=time.monotonic_ns(), **fields)
        self.socket.send(json.dumps(request, allow_nan=False).encode())
        return request

    def check(self):
        self.worker.check()
        with self.condition:
            for sequence, request in self.requests.items():
                if time.monotonic_ns()-request['submitted_monotonic_ns'] > self.ACK_TIMEOUT_NS:
                    raise TimeoutError(f'Gripper acknowledgement missing for 500 ms: sequence={sequence}; '
                                       'execution unknown, no automatic retry')

    @property
    def busy(self):
        with self.condition:
            awaiting_final_feedback = (self.last_result is not None and
                (not self.history or self.history[-1]['received_ns'] < self.last_result['completed_ns']))
            return (bool(self.operations or self.requests or self.ready_acks or awaiting_final_feedback)
                    or bool(self.history and self.history[-1]["busy"]))

    def sample(self, cutoff_ns):
        self.check()
        with self.condition:
            sample = next((dict(s) for s in reversed(self.history) if s["received_ns"] <= cutoff_ns), None)
        if sample is None or cutoff_ns - sample["received_ns"] > 150_000_000:
            raise RuntimeError("Missing/stale gripper feedback (>150 ms)")
        sample["age_ms"] = (cutoff_ns - sample["received_ns"]) / 1e6
        return sample

    def submit(self, command):
        if command not in ("open", "close", "stop"):
            raise ValueError("Unknown gripper command")
        self.check()
        with self.condition:
            if command != "stop" and self.busy:
                raise RuntimeError("Gripper busy")
            if command == 'stop' and 'stop' in self.operations.values():
                return dict(command='stop', duplicate=True, accepted=False)
            sequence = self.sequence
            self.sequence += 1
            request = dict(command=command, sequence=sequence, submitted_monotonic_ns=time.monotonic_ns())
            self.requests[sequence] = request
            self.operations[sequence] = command
            self.outgoing.append(sequence)
        return dict(request, awaiting_ack=True, accepted=False)

    def poll_acknowledgement(self):
        self.check()
        with self.condition:
            return self.ready_acks.popleft() if self.ready_acks else None

    def close(self):
        self.closing.set()
        with self.condition:
            self.outgoing.clear()
        try:
            if self.process.poll() is None:
                self._send("shutdown")
                self.process.wait(timeout=3)
            if self.process.returncode:
                raise backend_error(self.log_path, "Gripper did not stop cleanly")
        except (subprocess.TimeoutExpired, OSError):
            self.process.terminate()
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
            raise RuntimeError("Gripper shutdown not confirmed; inspect device")
        finally:
            self.worker.stop.set()
            self.socket.close()
            self.worker.close()
            self.log.close()
