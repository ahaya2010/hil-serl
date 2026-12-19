"""Live-readiness gates, exercised with fixtures; never connects to hardware."""

from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_fr3_axis_ready import validate_communication


class CommunicationGate(unittest.TestCase):
    def test_requires_idle_fresh_error_free_feedback_and_unchanged_counters(self):
        good = {"error": "", "elapsed_s": 10., "final_has_errors": False,
                "initial_mode": 1, "final_mode": 1, "non_idle_samples": 0,
                "loop": {"max_ms": 1.5}, "read": {"max_ms": .3}}
        counts = {"rx_errors": 2, "rx_crc_errors": 1, "rx_dropped": 0}
        validate_communication(good, counts, counts)
        for key, value in (("error", "timeout"), ("elapsed_s", 3),
                           ("final_has_errors", True), ("initial_mode", 0),
                           ("final_mode", 0), ("non_idle_samples", 1),
                           ("loop", {"max_ms": 10.1}), ("read", {"max_ms": 10.1})):
            bad = deepcopy(good)
            bad[key] = value
            with self.assertRaises(RuntimeError):
                validate_communication(bad, counts, counts)
        for key in counts:
            changed = dict(counts)
            changed[key] += 1
            with self.assertRaises(RuntimeError):
                validate_communication(good, counts, changed)


if __name__ == "__main__":
    unittest.main()
