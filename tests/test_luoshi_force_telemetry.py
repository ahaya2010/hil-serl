"""Force API order, causal subset compatibility, missing/stale data; no devices."""
import copy
from pathlib import Path
from queue import Queue
from types import SimpleNamespace
import tempfile
import time
import unittest

from luoshi_env.force_telemetry import ForceSampler, ForceTimeline, configuration, read_sample
from luoshi_env.session_config import load, deployment, contract

ROOT = Path(__file__).resolve().parents[1]
SPEC = dict(enabled=True, hz=20, max_age_ms=150, max_skew_ms=75,
            arms={arm: dict(host_env='LUOSHI_ARM_'+arm.upper()+'_HOST', local_env='LUOSHI_LOCAL_HOST')
                  for arm in ('left', 'right')})


class Vector:
    def get(self):
        return self.value


class Force:
    def getEndTorque(self, frame, measured, external, torque, force, ec):
        assert frame == 'flange'
        measured.value = list(range(7))
        external.value = list(range(10, 17))
        torque.value = [20, 21, 22]
        force.value = [30, 31, 32]
        ec['ec'] = 0


SDK = SimpleNamespace(PyTypeVectorDouble=Vector, FrameType=SimpleNamespace(flange='flange'))


class ForceTests(unittest.TestCase):
    def test_current_v5_collects_only_the_controlled_left_arm(self):
        config = load(ROOT/'configs/luoshi_session/insertion-v5.example.json')
        spec = configuration(config, 'synthetic')
        self.assertEqual(list(spec['arms']), ['left'])
        self.assertEqual(set(spec['arms']) - set(config['arm_order']), set())
        timeline = ForceTimeline(spec)
        row = read_sample(None, None, 'left', 0, True)
        now = row['received_monotonic_ns'] + 1
        timeline.append('left', row, now)
        result = timeline.select(now + 1)
        self.assertTrue(result['valid'])
        self.assertEqual(list(result['arms']), ['left'])
        self.assertEqual(result['receipt_skew_ms'], 0)

    def test_sdk_argument_order_and_error_no_fabricated_zero(self):
        row = read_sample(SDK, Force(), 'left', 0)
        self.assertTrue(row['valid'])
        self.assertEqual(row['external_torque_measured'], list(range(10, 17)))
        self.assertEqual(row['cart_force'], [30, 31, 32])
        self.assertEqual(row['cart_torque'], [20, 21, 22])
        class Broken:
            def getEndTorque(self, *args):
                args[-1]['ec'] = -1
        bad = read_sample(SDK, Broken(), 'left', 1)
        self.assertFalse(bad['valid'])
        self.assertIsNone(bad['joint_torque_measured'])

    def test_recording_extra_does_not_change_checkpoint_contract(self):
        config = load(ROOT/'configs/luoshi_session/insertion-v5.example.json')
        config.pop('force_telemetry', None)
        arms, cameras = deployment(config, 'synthetic')
        before = contract(config, 'synthetic', arms, cameras)
        config['force_telemetry'] = SPEC
        spec = configuration(config, 'synthetic')
        self.assertEqual(set(spec['arms']), {'left', 'right'})
        self.assertEqual(before, contract(config, 'synthetic', arms, cameras))
        self.assertEqual(before['state_shape'], [1, 23])
        self.assertEqual(before['action_shape'], [6])

    def test_alignment_causal_stale_missing_and_skew(self):
        spec = dict(SPEC)
        t = ForceTimeline(spec)
        self.assertFalse(t.select(1_000_000_000)['valid'])
        for arm, stamp in [('left', 950_000_000), ('right', 960_000_000)]:
            row = read_sample(None, None, arm, 0, True)
            row['received_monotonic_ns'] = stamp
            t.append(arm, row, stamp + 1)
        self.assertTrue(t.select(1_000_000_000)['valid'])
        self.assertFalse(t.select(900_000_000)['valid'])
        self.assertFalse(t.select(1_200_000_000)['valid'])
        row = read_sample(None, None, 'left', 1, True)
        row['received_monotonic_ns'] = 1_050_000_000
        t.append('left', row, 1_050_000_001)
        self.assertFalse(t.select(1_060_000_000)['valid'])  # 90 ms skew
        row['received_monotonic_ns'] = 1_059_000_000
        t.append('right', dict(row, arm='right'), 1_070_000_000)
        self.assertFalse(t.select(1_060_000_000)['valid'])  # future publication excluded

    def test_sampler_reads_only_supplied_connection_and_stops(self):
        class Robot:
            def forceControl(self):
                return Force()
        with tempfile.TemporaryDirectory() as root:
            q = Queue()
            sampler = ForceSampler(root, 'left', SDK, Robot(), q, SPEC).start()
            event = q.get(timeout=1)
            self.assertTrue(event['payload']['valid'])
            report = sampler.close()
            self.assertEqual(report['status'], 'passed')
            self.assertTrue((Path(root)/'force_telemetry/left/samples.json').is_file())


if __name__ == '__main__':
    unittest.main()
