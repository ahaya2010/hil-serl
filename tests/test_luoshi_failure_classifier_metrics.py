import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from evaluate_luoshi_failure_classifier import negative_metrics


class FailureClassifierMetricsTests(unittest.TestCase):
    def test_strict_threshold_and_negative_only_metrics(self):
        m = negative_metrics([0., .85, .86, 1.])
        self.assertEqual(m['fp'], 2)
        self.assertEqual(m['tn'], 2)
        self.assertEqual(m['accuracy'], .5)
        self.assertEqual(m['specificity'], .5)
        self.assertIsNone(m['positive_recall'])
        self.assertIsNone(m['roc_auc'])
        self.assertEqual(m['positive_precision'], 0.)

    def test_no_predicted_positive_has_no_precision(self):
        m = negative_metrics([0., .1])
        self.assertEqual(m['false_positive_rate'], 0.)
        self.assertIsNone(m['positive_precision'])

    def test_invalid_probabilities_rejected(self):
        for p in ([], [float('nan')], [-.1], [1.1]):
            with self.assertRaises(ValueError):
                negative_metrics(p)


if __name__ == '__main__':
    unittest.main()
