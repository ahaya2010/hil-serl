"""Persistent camera preview with exclusive, acknowledged collection leases.

Only the idle worker opens the SDK. During collection the HTTP relay receives
images from the existing recorder. The same flock protects both owners.
"""
from contextlib import contextmanager
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import threading
import time
from urllib.parse import parse_qs, urlparse
from urllib.error import HTTPError, URLError
from urllib.request import Request, build_opener, ProxyHandler
import uuid

import numpy as np

from .operator_preview import PreviewSlot, PAGE, render, display_crop

SERVICE = 'luoshi-persistent-preview-v1'


def request(port, path, payload=None, *, data=None, headers=None, timeout=12):
    if payload is not None:
        data = json.dumps(payload).encode()
    req = Request(f'http://127.0.0.1:{port}{path}', data=data, headers=headers or {})
    try:
        with build_opener(ProxyHandler({})).open(req, timeout=timeout) as response:
            return json.loads(response.read())
    except HTTPError as exc:
        with exc:
            detail = exc.read(4096).decode('utf-8', errors='replace')
        raise RuntimeError(f'Preview {path} on port {port}: HTTP {exc.code}: {detail}') from exc


class CameraOwner:
    def __init__(self, spec, serial, factory=None):
        self.spec, self.serial = spec, serial
        width, height = spec.get('raw_size', [640, 480])
        self.slot = PreviewSlot(mp.get_context('spawn'), width, height)
        self.mutex = threading.RLock()
        self.released = threading.Event()
        self.released.set()
        self.stop = threading.Event()
        self.token = None
        self.deadline = 0
        self.state, self.error = 'starting', None
        self.factory = factory
        self.frames = 0
        self.last_shape = None
        self.last_received_ns = 0

    def acquire(self, token, serial):
        with self.mutex:
            if serial != self.serial or (self.token and self.token != token):
                raise ValueError('Camera/lease mismatch or another collector owns preview')
            self.token, self.deadline = token, time.monotonic() + 20
            self.state = 'handoff'
        if not self.released.wait(10):
            raise RuntimeError('Camera SDK did not close; collection must not open it')
        with self.mutex:
            self.state = 'collection'

    def heartbeat(self, token):
        with self.mutex:
            if self.token != token:
                raise ValueError('Unknown collection lease')
            self.deadline = time.monotonic() + 20

    def release(self, token):
        with self.mutex:
            if self.token != token:
                raise ValueError('Unknown collection lease')
            self.token = None
            self.state = 'handoff'

    def append(self, sample):
        self.frames += 1
        self.last_shape = list(sample.data['rgb'].shape)
        self.last_received_ns = sample.received_ns
        self.slot.publish(sample.data['rgb'], sample.received_ns)

    def run(self):
        from usb_insertion.session_lock import hardware_session
        from usb_insertion.sources import realsense_worker
        lock_path = Path('/tmp') / ('luoshi-capture-' + hashlib.sha256(self.serial.encode()).hexdigest()[:24] + '.lock')
        while not self.stop.is_set():
            with self.mutex:
                if self.token and time.monotonic() > self.deadline:
                    self.token = None
                idle = self.token is None
                if idle:
                    self.released.clear()
            if not idle:
                self.stop.wait(.1)
                continue
            worker = None
            try:
                with hardware_session(lock_path):
                    try:
                        factory = self.factory or realsense_worker
                        worker = factory(self, self.serial, source='preview',
                                         image_settings=self.spec.get('image_settings'),
                                         resolution=tuple(self.spec.get('raw_size', [640, 480])))
                        self.state, self.error = 'idle_live', None
                        while not self.stop.wait(.05):
                            with self.mutex:
                                if self.token:
                                    break
                            worker.check()
                    finally:
                        if worker is not None:
                            worker.close()
                            # Never acknowledge release if an SDK thread is still alive.
                            if worker.thread.is_alive():
                                raise RuntimeError('Preview SDK worker still alive')
            except Exception as exc:
                self.error = f'{type(exc).__name__}: {exc}'
                self.state = 'unavailable'
                if worker is not None and worker.thread.is_alive():
                    # Retain the process/lease barrier. No second camera open.
                    self.stop.set()
                    return
            finally:
                if worker is None or not worker.thread.is_alive():
                    self.released.set()
            self.stop.wait(.1)

    def health(self):
        with self.mutex:
            return dict(service=SERVICE, serial=self.serial, state=self.state,
                        error=self.error, leased=bool(self.token), pid=os.getpid(), frames=self.frames,
                        last_shape=self.last_shape, slot_shape=self.slot.shape,
                        frame_age_ms=(time.monotonic_ns()-self.last_received_ns)/1e6 if self.last_received_ns else None)


def serve(spec, serial, port):
    import cv2
    cv2.setNumThreads(1)
    owner = CameraOwner(spec, serial)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, body, kind='application/json', status=200, age=None):
            try:
                self.send_response(status)
                self.send_header('Content-Type', kind)
                self.send_header('Content-Length', str(len(body)))
                self.send_header('Cache-Control', 'no-store')
                if age is not None:
                    self.send_header('X-Frame-Age-Ms', str(round(age, 1)))
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                pass

        def do_GET(self):
            self.connection.settimeout(2)
            if self.path == '/health':
                self.reply(json.dumps(owner.health()).encode())
            elif self.path == '/':
                self.reply(PAGE.replace('__RAW_WIDTH__', str(owner.slot.shape[1])).encode(), 'text/html; charset=utf-8')
            elif urlparse(self.path).path == '/frame.jpg':
                frame = owner.slot.read()
                if frame is None:
                    self.reply(b'Camera handoff or no fresh frame', 'text/plain', 503)
                    return
                rgb, age = frame
                crop = display_crop(spec.get('crop_xyxy'), rgb.shape, parse_qs(urlparse(self.path).query))
                ok, jpg = cv2.imencode('.jpg', render(rgb, crop), [cv2.IMWRITE_JPEG_QUALITY, 92])
                self.reply(jpg.tobytes() if ok else b'', 'image/jpeg', 200 if ok else 503, age)
            else:
                self.reply(b'Not found', 'text/plain', 404)

        def do_POST(self):
            self.connection.settimeout(12)
            try:
                length = int(self.headers.get('Content-Length', 0))
                if not 0 < length <= 8_000_000:
                    raise ValueError('Invalid request size')
                body = self.rfile.read(length)
                if self.path == '/capture-frame':
                    with owner.mutex:
                        owner.heartbeat(self.headers.get('X-Lease'))
                        stamp = int(self.headers['X-Received-Ns'])
                        if not 0 <= time.monotonic_ns() - stamp <= 500_000_000:
                            raise ValueError('Stale relay frame')
                        bgr = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR)
                        if bgr is None or bgr.shape != owner.slot.shape:
                            raise ValueError('Wrong frame shape')
                        owner.slot.publish(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), stamp)
                else:
                    payload = json.loads(body)
                    if self.path == '/lease/start':
                        owner.acquire(payload['token'], payload['serial'])
                    elif self.path == '/lease/heartbeat':
                        owner.heartbeat(payload['token'])
                    elif self.path == '/lease/end':
                        owner.release(payload['token'])
                    else:
                        raise ValueError('Unknown endpoint')
                self.reply(b'{"ok":true}')
            except Exception as exc:
                print(f'{time.strftime("%Y-%m-%d %H:%M:%S")} {self.path}: {type(exc).__name__}: {exc}', flush=True)
                self.reply(json.dumps(dict(error=str(exc))).encode(), status=409)

    with ThreadingHTTPServer(('127.0.0.1', port), Handler) as server:
        worker = threading.Thread(target=owner.run, daemon=True)
        worker.start()
        try:
            server.serve_forever(poll_interval=.2)
        finally:
            owner.stop.set()
            worker.join(8)


def ensure_service(config_path, camera, port, serial):
    from .session_config import ROOT
    try:
        health = request(port, '/health', timeout=1)
    except Exception as exc:
        # A timeout still means a listener may own this port. Only start a
        # service when the OS explicitly reports that no listener exists.
        reason = exc.reason if isinstance(exc, URLError) else exc
        if not isinstance(reason, ConnectionRefusedError):
            raise RuntimeError(
                f'Preview health check failed on port {port}: {exc}. '
                'No new service started; inspect the existing listener or use --preview-port.'
            ) from exc
        logdir = ROOT / 'runs/luoshi_hil/diagnostics/preview-service'
        logdir.mkdir(parents=True, exist_ok=True)
        with (logdir / f'port-{port}.log').open('ab') as log:
            process = subprocess.Popen(['bash', str(ROOT/'scripts/luoshi_python.sh'), '-B',
                str(ROOT/'scripts/luoshi_preview_service.py'), '--config', str(config_path),
                '--camera', camera, '--port', str(port)], cwd=ROOT, stdout=log,
                stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
        for _ in range(80):
            try:
                health = request(port, '/health', timeout=.5)
                break
            except Exception:
                if process.poll() is not None:
                    raise RuntimeError(f'Preview service exited; see {logdir}')
                time.sleep(.1)
        else:
            raise RuntimeError(f'Preview service startup timed out; see {logdir}')
    if health.get('service') != SERVICE or health.get('serial') != serial:
        raise RuntimeError('Preview port belongs to another service/camera; do not steal device')
    return health


@contextmanager
def capture_lease(port, serial):
    token = uuid.uuid4().hex
    stop = threading.Event()
    thread = None
    try:
        request(port, '/lease/start', dict(token=token, serial=serial))
        def heartbeat():
            while not stop.wait(3):
                try:
                    request(port, '/lease/heartbeat', dict(token=token), timeout=1)
                except Exception:
                    pass  # flock still prevents idle preview stealing a live camera.
        thread = threading.Thread(target=heartbeat, daemon=True)
        thread.start()
        yield token
    finally:
        stop.set()
        if thread:
            thread.join(2)
        try:
            request(port, '/lease/end', dict(token=token), timeout=2)
        except Exception:
            pass  # Expiry + shared camera flock recover after a crashed client.


def relay(slot, crop, port, stop, token):
    import cv2
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    cv2.setNumThreads(1)
    while not stop.wait(.1):
        frame = slot.read()
        if frame is None:
            continue
        rgb, age = frame
        stamp = time.monotonic_ns() - int(age * 1e6)
        ok, jpg = cv2.imencode('.jpg', cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
        if ok:
            try:
                request(port, '/capture-frame', data=jpg.tobytes(), headers={
                    'X-Lease': token, 'X-Received-Ns': str(stamp)}, timeout=.5)
            except Exception:
                pass  # Preview loss never blocks recording or robot control.
