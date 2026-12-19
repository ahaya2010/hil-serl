import unittest

import numpy as np

from nubelax_sim.reward_history import resample_state_history, ControllerStateHistory


class HistoryTests(unittest.TestCase):
    def test_controller_history_exact_millisecond_alignment(self):
        history = ControllerStateHistory()
        for ms in range(252):
            history.record(np.full(19,ms,np.float32),ms*1000000)
        np.testing.assert_array_equal(history.sample()[:,0],[51,101,151,201,251])
        history.clear()
        history.record(np.zeros(19),900000000)
        np.testing.assert_array_equal(history.sample(),np.zeros((5,19)))

    def test_controller_history_rejects_missing_samples(self):
        history = ControllerStateHistory()
        history.record(np.zeros(19),0)
        history.record(np.ones(19),201000000)
        with self.assertRaises(ValueError):
            history.sample()

    def test_short_terminal_step_preserves_elapsed_time(self):
        milliseconds = np.array([0, 50, 100, 150, 200, 250, 251])
        states = np.repeat(milliseconds[:, None], 19, axis=1).astype(float)
        states[:, 3:6] = 0
        history = resample_state_history(states, milliseconds*1000000, 6, .05)
        np.testing.assert_allclose(history[:, 0], [1,51,101,151,201,251])
        self.assertNotEqual(history[1, 0], states[-5, 0])

    def test_padding_and_rotation_branch_cut(self):
        states = np.zeros((2, 19))
        states[:, 0] = [1, 2]
        states[:, 3] = [np.pi-.01, -np.pi+.01]
        history = resample_state_history(states, [0,100000000], 4, .05)
        np.testing.assert_allclose(history[:, 0], [1,1,1.5,2])
        self.assertAlmostEqual(float(history[-2, 3]), np.pi, places=6)

    def test_nonmonotonic_clock_rejected(self):
        with self.assertRaises(ValueError):
            resample_state_history(np.zeros((2,19)), [2,1], 6, .05)

    def test_hermite_uses_measured_velocity_for_deceleration(self):
        states = np.zeros((2,19))
        states[:,0] = [0., .01]
        states[:,6] = [.2, 0.]
        history = resample_state_history(states, [0,100000000], 3, .05, 'hermite')
        self.assertAlmostEqual(float(history[1,0]), .0075, places=8)
        np.testing.assert_allclose(history[[0,2],0], states[:,0])


if __name__ == '__main__':
    unittest.main()
