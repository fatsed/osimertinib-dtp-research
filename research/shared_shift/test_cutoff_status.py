"""Regression tests for the release-facing cutoff status API."""
import unittest
import numpy as np
from shared_shift import checked_cutoff_interval, cutoff_interval, ba_bounds


class CutoffStatusTests(unittest.TestCase):
    def test_gap_condition_inclusive(self):
        interval, status = checked_cutoff_interval([[0.5, 1.0]], [0, 0.5], [0.5])
        self.assertEqual(interval, (0.0, 1.0))
        self.assertEqual(status, "exact")

    def test_discrete_gap_counterexample(self):
        interval, status = checked_cutoff_interval([[0.5, 1.0]], [0, 0.1], [0.5])
        self.assertEqual(interval, (0.4, 1.0))
        self.assertEqual(status, "outer_only")

    def test_all_references_must_pass(self):
        interval, status = checked_cutoff_interval([[0, 1], [0.5, 1.5]], [0, 0.5], [0.1, 0.6])
        self.assertEqual(interval, (0.0, 1.0))
        self.assertEqual(status, "outer_only")

    def test_empty_outer_interval_is_infeasible(self):
        interval, status = checked_cutoff_interval([[0, 0], [2, 2]], [0, 1], [0, 0])
        self.assertGreater(interval[0], interval[1])
        self.assertEqual(status, "infeasible")

    def test_invalid_gap_bounds(self):
        for gaps in ([], [-1], [np.nan], [np.inf], [0, 0]):
            with self.subTest(gaps=gaps), self.assertRaises(ValueError):
                checked_cutoff_interval([[0, 1]], [0, 1], gaps)

    def test_legacy_api_unchanged(self):
        ref, source = [[0, 1], [0.5, 1.5]], [0, 0.5]
        interval, status = checked_cutoff_interval(ref, source, [0.1, 0.2])
        self.assertEqual(interval, cutoff_interval(ref, source))
        self.assertEqual(status, "exact")

    def test_tied_events_and_strict_positive_rule(self):
        self.assertEqual(ba_bounds([True, False], [[0, 0], [0, 0]], (0, 0)),
                         ((0.5, 0.5), (0.5, 0.5)))


if __name__ == "__main__":
    unittest.main()
