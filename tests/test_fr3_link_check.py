"""Independent link diagnosis; no robot APIs or network mutations."""

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('link_check', ROOT/'scripts/fr3_link_check.py')
link = importlib.util.module_from_spec(spec)
spec.loader.exec_module(link)
from usb_insertion.sources import communication_diagnosis


GOOD = ('100 packets transmitted, 100 received, 0% packet loss, time 2000ms\n'
        'rtt min/avg/max/mdev = 0.100/0.200/0.500/0.030 ms\n')
NETWORK = dict(comparable=True, delta=dict(rx_packets=100, rx_crc_errors=0, rx_errors=0),
               after=dict(interface='test0'))


class LinkCheckTests(unittest.TestCase):
    def test_clean_baseline_is_never_fci_certification(self):
        result = link.assess_ping(GOOD, 0, NETWORK)
        self.assertTrue(result['basic_link_check_passed'])
        self.assertFalse(result['fci_control_validated'])
        self.assertFalse(result['network_settings_changed'])

    def test_loss_crc_latency_missing_output_and_counter_reset_fail(self):
        cases = [
            (GOOD.replace('100 received, 0%', '97 received, 3%'), 1, NETWORK),
            (GOOD, 0, dict(NETWORK, delta=dict(rx_packets=100, rx_errors=1, rx_crc_errors=1))),
            (GOOD.replace('/0.500/', '/1.001/'), 0, NETWORK),
            ('', 2, NETWORK),
            (GOOD, 0, dict(comparable=False, reason='counter_reset_during_session')),
        ]
        for output, code, network in cases:
            with self.subTest(output=output, code=code, network=network):
                self.assertFalse(link.assess_ping(output, code, network)['basic_link_check_passed'])

    def test_probe_is_bounded_bound_to_interface_and_persists_no_address(self):
        before = dict(available=True, interface='test0', counters=dict(rx_packets=0, rx_crc_errors=0))
        after = dict(before, counters=dict(rx_packets=100, rx_crc_errors=0))
        with patch.object(link, 'network_snapshot', side_effect=[before, after]), \
                patch.object(link.subprocess, 'run', return_value=SimpleNamespace(
                    stdout='PING 192.0.2.1 from 192.0.2.2\n'+GOOD, returncode=0)) as run:
            result = link.check_link('192.0.2.1', 2)
        self.assertTrue(result['basic_link_check_passed'])
        command = run.call_args.args[0]
        self.assertEqual(command[0], '/usr/bin/ping')
        self.assertEqual(command[command.index('-I')+1], 'test0')
        self.assertEqual(run.call_args.kwargs['timeout'], 7)
        self.assertNotIn('192.0.2.', json.dumps(result))

    def test_no_counters_does_not_send_probe(self):
        with patch.object(link, 'network_snapshot', return_value=dict(available=False)), \
                patch.object(link.subprocess, 'run') as run:
            with self.assertRaises(RuntimeError):
                link.check_link('192.0.2.1', 2)
        run.assert_not_called()

    def test_main_saves_failure_without_starting_controller(self):
        with tempfile.TemporaryDirectory() as temp, \
                patch.object(link, 'ROOT', Path(temp)), \
                patch.dict(link.os.environ, FR3_ROBOT_HOST='192.0.2.1'), \
                patch.object(link, 'check_link', return_value=dict(basic_link_check_passed=False)) as probe, \
                patch('builtins.print'):
            output = Path(temp)/'probe'
            self.assertEqual(link.main(['--output', str(output), '--seconds', '1']), 1)
            self.assertFalse(json.loads((output/'report.json').read_text())['basic_link_check_passed'])
            self.assertEqual(probe.call_count, 1)
            with self.assertRaises(FileExistsError):
                link.main(['--output', str(output)])
            self.assertEqual(probe.call_count, 1)


class CommunicationDiagnosisTests(unittest.TestCase):
    def test_actual_stale_then_native_loss_message_reports_interface_evidence(self):
        failure = ('TimingError: Stale robot state; backend shutdown: Native backend stopped: '
                   'control_command_success_rate: 0.6138 packets lost in a row in the last sample: 38')
        result = communication_diagnosis(failure, dict(NETWORK,
            delta=dict(rx_crc_errors=29, rx_errors=56)))
        self.assertTrue(result['network_receive_errors'])
        self.assertFalse(result['component_root_cause_confirmed'])
        self.assertIn('CRC +29', result['message'])

    def test_stale_or_force_fault_alone_is_not_assumed_communication_fault(self):
        for failure in (None, 'TimingError: Stale robot state', 'Estimated K-frame wrench exceeds limit'):
            self.assertIsNone(communication_diagnosis(failure, NETWORK))

    def test_no_new_crc_does_not_blame_cable_or_accumulated_error_count(self):
        for network in (None, NETWORK, dict(comparable=False, after=dict(counters=dict(rx_crc_errors=1500)))):
            result = communication_diagnosis('communication_constraints_violation', network)
            self.assertFalse(result['network_receive_errors'])
            self.assertFalse(result['component_root_cause_confirmed'])


if __name__ == '__main__':
    unittest.main()
