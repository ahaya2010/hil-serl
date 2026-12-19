"""Camera lease ownership tests use a fake camera, never real hardware."""
import hashlib
from io import BytesIO
from pathlib import Path
import threading
import time
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError
import uuid
import numpy as np
from usb_insertion.timing import Sample

from luoshi_env.preview_service import CameraOwner, SERVICE, ensure_service, request, capture_lease
from usb_insertion.session_lock import hardware_session


class FakeWorker:
    def __init__(self, *args, **kwargs):
        self.stop = threading.Event()
        self.thread = threading.Thread(target=lambda: self.stop.wait(), daemon=True)
        self.thread.start()

    def check(self):
        pass

    def close(self):
        self.stop.set()
        self.thread.join(1)


class PreviewLeaseTests(unittest.TestCase):
    def test_http_conflict_preserves_server_error(self):
        body = BytesIO(b'{"error":"Camera SDK did not close; collection must not open it"}')
        error = HTTPError('http://127.0.0.1:39208/lease/start', 409, 'Conflict', {}, body)
        with patch('luoshi_env.preview_service.build_opener') as opener:
            opener.return_value.open.side_effect = error
            with self.assertRaisesRegex(RuntimeError, 'HTTP 409.*Camera SDK did not close'):
                request(39208, '/lease/start', {'token': 'one', 'serial': 'test'})
        self.assertTrue(body.closed)

    def test_lease_is_released_when_collector_startup_fails(self):
        calls = []
        def call(port, path, payload, **kwargs):
            calls.append((path, payload['token']))
        with patch('luoshi_env.preview_service.request', side_effect=call):
            with self.assertRaisesRegex(ValueError, 'payload mismatch'):
                with capture_lease(39208, 'test'):
                    raise ValueError('payload mismatch')
        self.assertEqual([path for path, _ in calls], ['/lease/start', '/lease/end'])
        self.assertEqual(calls[0][1], calls[1][1])

    def test_unresponsive_listener_does_not_spawn_competing_service(self):
        for error in (TimeoutError('timed out'), URLError(TimeoutError('timed out'))):
            with self.subTest(error=error), \
                    patch('luoshi_env.preview_service.request', side_effect=error), \
                    patch('luoshi_env.preview_service.subprocess.Popen') as spawn:
                with self.assertRaisesRegex(RuntimeError, 'No new service started'):
                    ensure_service('unused.json', 'wrist_right', 39207, 'right-camera')
                spawn.assert_not_called()

    def test_refused_port_starts_service_and_reuses_matching_camera(self):
        health = dict(service=SERVICE, serial='right-camera')
        with tempfile.TemporaryDirectory() as directory, \
                patch('luoshi_env.session_config.ROOT', Path(directory)), \
                patch('luoshi_env.preview_service.request', side_effect=[
                URLError(ConnectionRefusedError()), health, health]), \
                patch('luoshi_env.preview_service.subprocess.Popen') as spawn:
            self.assertEqual(ensure_service('unused.json', 'wrist_right', 39207, 'right-camera'), health)
            self.assertEqual(ensure_service('unused.json', 'wrist_right', 39207, 'right-camera'), health)
            spawn.assert_called_once()

    def test_other_camera_is_not_replaced(self):
        with patch('luoshi_env.preview_service.request', return_value=dict(service=SERVICE, serial='left-camera')), \
                patch('luoshi_env.preview_service.subprocess.Popen') as spawn:
            with self.assertRaisesRegex(RuntimeError, 'another service/camera'):
                ensure_service('unused.json', 'wrist_right', 39207, 'right-camera')
            spawn.assert_not_called()

    def test_handoff_releases_flock_before_ack_and_resumes_after_capture(self):
        serial='test-'+uuid.uuid4().hex
        owner=CameraOwner({'raw_size':[64,48]},serial,factory=FakeWorker)
        thread=threading.Thread(target=owner.run,daemon=True)
        thread.start()
        path=Path('/tmp')/('luoshi-capture-'+hashlib.sha256(serial.encode()).hexdigest()[:24]+'.lock')
        try:
            deadline=time.monotonic()+2
            while owner.state!='idle_live' and time.monotonic()<deadline:
                time.sleep(.02)
            self.assertEqual(owner.state,'idle_live')
            with self.assertRaises(RuntimeError):
                with hardware_session(path):
                    pass
            owner.acquire('one',serial)
            with hardware_session(path):
                self.assertEqual(owner.state,'collection')
                with self.assertRaises(ValueError):
                    owner.acquire('two',serial)
                with self.assertRaises(ValueError):
                    owner.release('wrong')
                owner.release('one')
                # Even after release/TTL, the recorder flock remains authoritative.
                time.sleep(.25)
                self.assertNotEqual(owner.state,'idle_live')
            deadline=time.monotonic()+2
            while owner.state!='idle_live' and time.monotonic()<deadline:
                time.sleep(.02)
            self.assertEqual(owner.state,'idle_live')
        finally:
            owner.stop.set();thread.join(3)

    def test_actual_sample_schema_publishes_pixels(self):
        owner=CameraOwner({'raw_size':[64,48]},'test')
        stamp=time.monotonic_ns()
        rgb=np.full((48,64,3),71,np.uint8)
        owner.append(Sample('preview',1,stamp,1.,'test',dict(rgb=rgb)))
        frame=owner.slot.read()
        self.assertIsNotNone(frame)
        np.testing.assert_array_equal(frame[0],rgb)

    def test_wrong_camera_cannot_acquire(self):
        owner=CameraOwner({'raw_size':[64,48]},'test')
        with self.assertRaises(ValueError):
            owner.acquire('one','another')
        self.assertIsNone(owner.token)
