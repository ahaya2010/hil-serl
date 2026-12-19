import unittest

from luoshi_env.input_diagnostics import MotionInputDiagnostics


class InputDiagnosticsTests(unittest.TestCase):
    def test_neutral_wait_is_not_an_expiration(self):
        d = MotionInputDiagnostics(.25, .08)
        d.motion([.01]*6, 0)
        d.poll(10_000_000_000)
        self.assertEqual(d.summary()['nonzero_expiration_events'], 0)

    def test_polling_does_not_refresh_axis_timestamp(self):
        d = MotionInputDiagnostics(.25, .08)
        d.motion([.2,0,0,0,0,0], 0)
        for i in range(301):
            d.poll(i*1_000_000)
        r = d.summary()
        self.assertEqual(r['nonzero_expiration_events'], 1)
        self.assertEqual(r['max_poll_gap_ms'], 1)
        self.assertEqual(r['max_nonzero_sample_age_ms'], 300)
        self.assertEqual(r['last_motion_monotonic_ns'], 0)

    def test_late_neutral_packet_preserves_gap_evidence(self):
        d = MotionInputDiagnostics(.25, .08)
        d.motion([.2]*6, 0)
        d.poll(0)
        d.motion([0]*6, 300_000_000)
        d.poll(300_000_000)
        self.assertEqual(d.expirations, 1)
        self.assertEqual(d.summary()['max_poll_gap_ms'], 300)

    def test_fresh_identical_packets_and_exact_boundary_are_valid(self):
        d = MotionInputDiagnostics(.25, .08)
        for i in range(10):
            d.motion([.2]*6, i*250_000_000)
        self.assertEqual(d.expirations, 0)

    def test_evidence_is_bounded(self):
        d = MotionInputDiagnostics(.25, .08)
        for i in range(30):
            d.motion([.2]*6, i*300_000_000)
        self.assertEqual(d.expirations, 29)
        self.assertEqual(len(d.events), 10)


if __name__ == '__main__':
    unittest.main()
