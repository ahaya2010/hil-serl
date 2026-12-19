"""Offline regression for trace recovery, time gaps and continuous mouse input."""

import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
import plot_fr3_motion as plot
from usb_insertion.mouse import MouseGate, MouseSample


class MotionDiagnosticsTests(unittest.TestCase):
    def test_partial_trace_retains_only_whole_records(self):
        dtype = np.dtype([('host_ns', '<i8'), ('robot_ms', '<i8'), ('q', '<f8', (7,))])
        header = dict(fields=[['host_ns', '<i8', 1], ['robot_ms', '<i8', 1], ['q', '<f8', 7]],
                      record_bytes=dtype.itemsize)
        encoded = json.dumps(header).encode()
        rows = np.zeros(2, dtype=dtype)
        rows['robot_ms'] = [100, 101]
        rows['q'][:, 0] = [.1, .2]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'trace.bin'
            path.write_bytes(b'FR3TRC1\n'+struct.pack('<Q', len(encoded))+encoded+rows.tobytes()+b'bad')
            _, result, remainder = plot.read_trace(path)
            self.assertEqual(remainder, 3)
            np.testing.assert_array_equal(result['robot_ms'], [100, 101])
            np.testing.assert_allclose(result['q'][:, 0], [.1, .2])

    def test_column_major_tcp_and_missing_intervals_are_not_interpolated(self):
        matrix = np.eye(4)
        matrix[:3, 3] = [.1, .2, .3]
        np.testing.assert_allclose(plot.matrices([matrix.ravel(order='F')])[0], matrix)
        t = np.array([0., .001, .1, .101])
        values = np.array([[0.], [.001], [10.], [10.001]])
        _, derivative = plot.derivative(values, t, .003)
        self.assertTrue(np.isnan(derivative[1, 0]))
        np.testing.assert_allclose(derivative[[0, 2], 0], [1, 1])
        xt, yt = plot.break_gaps(t, values, .003)
        self.assertTrue(np.isnan(xt[2]) and np.isnan(yt[2, 0]))
        np.testing.assert_allclose(yt[[0, 1, 3, 4]], values)

    def test_continuous_deadzone_retains_zero_gate_and_full_scale(self):
        gate = MouseGate(enable_mode='toggle', deadzone_mode='continuous')
        for raw, expected in [(0., 0.), (.079, 0.), (.08, 0.), (.080001, .000001/.92),
                              (-.080001, -.000001/.92), (.54, .5), (1., 1.), (-1., -1.)]:
            sample = MouseSample(np.full(6, raw), (0, 0), 100, 100)
            proposed, selected, _ = gate.select(sample, 100)
            np.testing.assert_allclose(proposed, expected, atol=1e-12)
            self.assertFalse(np.any(selected))  # Conditioning never bypasses toggle gate.
        legacy = MouseGate()
        proposed, _, _ = legacy.select(MouseSample(np.full(6, .08), (0, 0), 100, 100), 100)
        np.testing.assert_allclose(proposed, .08)


if __name__ == '__main__':
    unittest.main()
