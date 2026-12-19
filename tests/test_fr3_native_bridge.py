"""Exercise the actual local IPC receiver with a fake backend, without hardware."""

import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from usb_insertion.sources import NativeBridge, network_report, network_snapshot
from usb_insertion.timing import SensorBuffer


HELPER = '''
import json, os, socket, sys, time
channel = socket.socket(fileno=int(sys.argv[2]))
mode = os.environ['FR3_TEST_BRIDGE_MODE']
channel.send(json.dumps({'type': 'control_session', 'test': True}).encode())
request = json.loads(channel.recv(8192))
if mode == 'error':
    channel.send(json.dumps({'type': 'error', 'error':
        'Cannot fit bounded quintic at robot.invalid'}).encode())
    # The real backend can still be stopping the arm after reporting failure.
    time.sleep(.5)
    print('Cannot fit bounded quintic at robot.invalid', flush=True)
    sys.exit(1)
if mode == 'disconnect':
    print('Injected native failure', flush=True)
    sys.exit(1)
if mode in ('ack', 'close_brake'):
    channel.send(json.dumps({'type': 'ack', 'accepted_sequence': request['sequence'],
        'sent_monotonic_ns': request['sent_monotonic_ns']}).encode())
if mode == 'fallback':
    for index in range(2):
        channel.send(json.dumps({'type': 'ack', 'accepted_sequence': request['sequence'],
            'sent_monotonic_ns': request['sent_monotonic_ns'],
            'command_applied': bool(index), 'trajectory_sequence': request['sequence'] if index else 6,
            'planner_status': 'tracking' if index else 'budget_brake'}).encode())
        if index == 0:
            request = json.loads(channel.recv(8192))
channel.recv(8192)  # Wait for close/stop; silent mode deliberately sends no ack.
if mode == 'close_brake':
    channel.settimeout(.5)
    for i in range(400):
        channel.send(json.dumps({'type':'state', 'host_received_monotonic_ns':time.monotonic_ns(),
            'robot_time_ms':i, 'payload':'x'*8192}).encode())
    time.sleep(.2)
'''


class NativeBridgeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.helper = self.directory / 'fake_native'
        self.helper.write_text(f'#!{sys.executable}\n' + HELPER)
        self.helper.chmod(0o755)

    def start_bridge(self, mode):
        environment = dict(os.environ, FR3_TEST_BRIDGE_MODE=mode)
        bridge = NativeBridge(SensorBuffer(), self.helper, self.directory / 'native.log',
                              environment, self.directory / 'unused_limits.json')
        # Exclude process startup from acknowledgement timing, as the recorder
        # does when it waits for the initial state.
        deadline = time.monotonic() + 3
        while bridge.session is None and time.monotonic() < deadline:
            bridge.worker.check()
            time.sleep(.001)
        self.assertIsNotNone(bridge.session)
        return bridge

    def test_matching_acknowledgement(self):
        bridge = self.start_bridge('ack')
        try:
            request = bridge.command(7, [0.] * 6, False)
            ack = bridge.acknowledgement(7)
            self.assertEqual(ack['accepted_sequence'], 7)
            self.assertEqual(ack['sent_monotonic_ns'], request['sent_monotonic_ns'])
        finally:
            bridge.close()

    def test_close_drains_feedback_until_backend_braking_finishes(self):
        bridge = self.start_bridge('close_brake')
        bridge.command(7, [0.] * 6, False)
        bridge.acknowledgement(7)
        bridge.close()  # Would fill the IPC queue if receiver were stopped first.
        self.assertEqual(bridge.process.returncode, 0)
        self.assertFalse(bridge.worker.thread.is_alive())

    def test_fallback_ack_keeps_connection_alive_for_next_command(self):
        bridge = self.start_bridge('fallback')
        try:
            bridge.command(7, [.5, 0., 0., 0., 0., 0.], True)
            ack = bridge.acknowledgement(7)
            self.assertFalse(ack['command_applied'])
            self.assertEqual(ack['trajectory_sequence'], 6)
            self.assertEqual(ack['planner_status'], 'budget_brake')
            bridge.command(8, [-.5, 0., 0., 0., 0., 0.], True)
            self.assertTrue(bridge.acknowledgement(8)['command_applied'])
        finally:
            bridge.close()

    def test_error_wakes_ack_waiter_before_backend_cleanup(self):
        with patch.dict(os.environ, FR3_ROBOT_HOST='robot.invalid'):
            bridge = self.start_bridge('error')
            try:
                bridge.command(7, [0.] * 6, False)
                with self.assertRaisesRegex(RuntimeError, 'Cannot fit bounded quintic') as error:
                    bridge.acknowledgement(7, timeout=.2)
                self.assertIsNone(bridge.process.poll())
                self.assertNotIn('robot.invalid', str(error.exception))
                # Also fail immediately if a later call finds an already-latched error.
                with self.assertRaisesRegex(RuntimeError, 'Cannot fit bounded quintic'):
                    bridge.acknowledgement(8, timeout=0)
            finally:
                with self.assertRaisesRegex(RuntimeError, 'Cannot fit bounded quintic'):
                    bridge.close()

    def test_disconnect_reports_native_reason(self):
        bridge = self.start_bridge('disconnect')
        try:
            bridge.command(7, [0.] * 6, False)
            with self.assertRaisesRegex(RuntimeError, 'Injected native failure'):
                bridge.acknowledgement(7, timeout=.2)
        finally:
            with self.assertRaisesRegex(RuntimeError, 'Injected native failure'):
                bridge.close()

    def test_genuine_ack_timeout_still_stops(self):
        bridge = self.start_bridge('silent')
        try:
            bridge.command(7, [0.] * 6, False)
            with self.assertRaisesRegex(TimeoutError, 'within 40 ms'):
                bridge.acknowledgement(7)
        finally:
            bridge.close()


class NetworkCounterTests(unittest.TestCase):
    def test_snapshot_uses_route_and_does_not_persist_robot_address(self):
        with patch.dict(os.environ, FR3_ROBOT_HOST='robot.invalid'), \
                patch('usb_insertion.sources.subprocess.run',
                      return_value=SimpleNamespace(stdout='[{"dev":"eth-test"}]')) as command, \
                patch.object(Path, 'read_text', return_value='7'):
            snapshot = network_snapshot()
        self.assertTrue(snapshot['available'])
        self.assertEqual(snapshot['interface'], 'eth-test')
        self.assertEqual(snapshot['counters']['rx_crc_errors'], 7)
        self.assertEqual(command.call_args.args[0], ['ip', '-j', 'route', 'get', 'robot.invalid'])
        self.assertNotIn('robot.invalid', str(snapshot))

    def test_counter_probe_failure_is_optional_and_redacted(self):
        with patch.dict(os.environ, FR3_ROBOT_HOST='robot.invalid'), \
                patch('usb_insertion.sources.subprocess.run', side_effect=RuntimeError('robot.invalid')):
            snapshot = network_snapshot()
        self.assertFalse(snapshot['available'])
        self.assertNotIn('robot.invalid', str(snapshot))

    def test_deltas_require_same_interface_and_no_counter_reset(self):
        before = dict(available=True, interface='eth-test', counters={'rx_crc_errors': 12})
        after = dict(available=True, interface='eth-test', counters={'rx_crc_errors': 15})
        report = network_report(before, after)
        self.assertTrue(report['comparable'])
        self.assertEqual(report['delta']['rx_crc_errors'], 3)
        self.assertFalse(network_report(before, dict(after, interface='other'))['comparable'])
        report = network_report(before, dict(after, counters={'rx_crc_errors': 0}))
        self.assertFalse(report['comparable'])
        self.assertEqual(report['reason'], 'counter_reset_during_session')


if __name__ == '__main__':
    unittest.main()
