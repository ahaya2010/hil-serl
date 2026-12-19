"""No hardware: display isolation, shared frame freshness and HTTP rendering."""
import multiprocessing as mp
from pathlib import Path
from queue import Queue
import socket
import tempfile
import time
import unittest
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

import cv2
import numpy as np

from luoshi_env.capture import FrameSink
from luoshi_env.episodes import check_buffer_contract
from luoshi_env.operator_preview import PreviewSlot, serve, display_crop
from usb_insertion.timing import Sample


class PreviewTests(unittest.TestCase):
    def test_display_crop_clamps_clicks_without_mutating_config(self):
        crop = [240, 70, 432, 262]
        self.assertEqual(display_crop(crop, (480, 640, 3), {'cx': ['0'], 'cy': ['0']}), [0, 0, 192, 192])
        self.assertEqual(display_crop(crop, (480, 640, 3), {'cx': ['999'], 'cy': ['999']}), [448, 288, 640, 480])
        self.assertEqual(display_crop(crop, (480, 640, 3), {'cx': ['nan'], 'cy': ['0']}), crop)
        self.assertEqual(crop, [240, 70, 432, 262])

    def test_nonblocking_copy_throttle_and_staleness(self):
        slot = PreviewSlot(mp.get_context('spawn'), 16, 12)
        rgb = np.full((12, 16, 3), 30, np.uint8)
        self.assertTrue(slot.publish(rgb, 1_000_000_000))
        rgb[:] = 100
        self.assertTrue((slot.read(1_100_000_000)[0] == 30).all())
        self.assertFalse(slot.publish(rgb, 1_050_000_000))
        slot.lock.acquire()
        try:
            self.assertFalse(slot.publish(rgb, 1_200_000_000))
            self.assertIsNone(slot.read(1_200_000_000))
        finally:
            slot.lock.release()
        self.assertIsNone(slot.read(1_251_000_000))

    def test_broken_preview_does_not_break_recording(self):
        class Broken:
            def publish(self, *args):
                raise RuntimeError('display died')
        with tempfile.TemporaryDirectory() as temp:
            sink = FrameSink(Path(temp)/'wrist', 'wrist', Queue(), defer_sync=True,
                             operator_preview=Broken())
            sink.append(Sample('wrist', 1, time.monotonic_ns(), 1., 'test',
                               dict(rgb=np.zeros((12, 16, 3), np.uint8))))
            sink.close()
            self.assertEqual(sink.count, 1)
            self.assertIsNone(sink.operator_preview)

    def test_http_process_reads_same_slot_and_hides_stale_image(self):
        context = mp.get_context('spawn')
        slot, stop = PreviewSlot(context, 16, 12), context.Event()
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
        proc = context.Process(target=serve, args=(slot, [4, 2, 10, 8], port, stop))
        proc.start()
        try:
            for _ in range(100):
                try:
                    with urlopen(f'http://127.0.0.1:{port}/', timeout=1) as response:
                        self.assertIn(b'/frame.jpg', response.read())
                    break
                except URLError:
                    time.sleep(.05)
            else:
                self.fail('Preview did not start')
            slot.publish(np.full((12, 16, 3), 50, np.uint8), time.monotonic_ns())
            with urlopen(f'http://127.0.0.1:{port}/frame.jpg', timeout=1) as response:
                frame = cv2.imdecode(np.frombuffer(response.read(), np.uint8), cv2.IMREAD_COLOR)
                self.assertEqual(frame.shape, (12, 28, 3))
            time.sleep(.3)
            with self.assertRaises(HTTPError) as error:
                urlopen(f'http://127.0.0.1:{port}/frame.jpg', timeout=1)
            self.assertEqual(error.exception.code, 503)
        finally:
            stop.set()
            proc.join(3)
            if proc.is_alive():
                proc.terminate()
                proc.join()
        self.assertEqual(proc.exitcode, 0)

    def test_frozen_training_view_cannot_receive_recordings(self):
        with tempfile.TemporaryDirectory() as temp:
            (Path(temp)/'view.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'read-only'):
                check_buffer_contract(temp, 'unused')


if __name__ == '__main__':
    unittest.main()
