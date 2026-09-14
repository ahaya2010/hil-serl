"""Small checks for the controlled label experiment's measurements."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import numpy as np
from stage3_d35 import mean_metrics, paired_bootstrap, probe_indices


class LabelComparisonTests(unittest.TestCase):
    def test_probe_indices_include_boundaries_without_duplicates(self):
        values = probe_indices(60)
        self.assertEqual(values[0], 0)
        self.assertEqual(values[-1], 59)
        self.assertEqual(len(values), len(np.unique(values)))

    def test_gaussian_nll_and_raw_vs_clipped_error(self):
        result = mean_metrics(np.full((4, 6), 2.), np.ones((4, 6)), np.ones((4, 6)))
        np.testing.assert_allclose(result["rmse"], 1.)
        np.testing.assert_allclose(result["clip_rmse"], 0.)
        np.testing.assert_allclose(result["nll"], .5+.5*np.log(2*np.pi))

    def test_paired_bootstrap_identical_predictions_has_zero_difference(self):
        values = np.ones((12, 6))
        result = paired_bootstrap(values, values, np.zeros((12, 6)), np.repeat(np.arange(3), 4), repeats=50)
        np.testing.assert_array_equal(result, np.zeros((2, 2)))

    def test_paired_bootstrap_improvement_has_correct_sign(self):
        target = np.zeros((12, 6))
        result = paired_bootstrap(np.ones_like(target), target, target, np.repeat(np.arange(3), 4), repeats=50)
        np.testing.assert_allclose(result, np.ones((2, 2)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
