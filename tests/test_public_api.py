"""Public API smoke tests: NumPy-only, without model-fitting dependencies."""
import unittest

import numpy as np

from rankcert import (
    ba_bounds, box_bounds, calls, certify_cohort, chain_bounds,
    checked_cutoff_interval, dp_bounds, exact_bounds,
)


class PublicAPITests(unittest.TestCase):
    def test_rank_score_convention(self):
        for solver in (exact_bounds, dp_bounds, chain_bounds, box_bounds):
            with self.subTest(solver=solver.__name__):
                np.testing.assert_allclose(solver([2, -1], [0, 1]), [0, 0])
                np.testing.assert_allclose(solver([2, -1], [1, 0]), [1.5, 1.5])
                np.testing.assert_allclose(solver([2, -1], [0, np.nan]), [0, 1.5])

    def test_certified_cohort_and_boundary_abstention(self):
        result = certify_cohort([2, -1], 0, [[0, 1]], [0, 0],
                                [[0, 1], [1, 0]], [0, 1])
        self.assertEqual(result["status"], "exact")
        self.assertEqual(result["cutoff"], (0.0, 0.0))
        self.assertEqual(result["ba_bounds"], (1.0, 1.0))
        self.assertEqual(result["independent_ba_bounds"], (1.0, 1.0))
        self.assertEqual(result["decisions"], [0, 1])
        # BA uses score > cutoff. The conservative call at equality abstains.
        self.assertEqual(ba_bounds([0, 1], [[0, 0], [1.5, 1.5]], [0, 0])[0],
                         (1.0, 1.0))
        np.testing.assert_array_equal(calls([[-1, -1], [0, 0], [1, 1]], [0, 0]),
                                      [-1, 0, 1])

    def test_cutoff_statuses(self):
        self.assertEqual(checked_cutoff_interval([[.5, 1]], [0, .5], [.5])[1],
                         "exact")
        self.assertEqual(checked_cutoff_interval([[.5, 1]], [0, .1], [.5])[1],
                         "outer_only")
        result = certify_cohort([2, -1], 0, [[0, 1], [1, 0]], [0, 0],
                                [[0, 1], [1, 0]], [0, 1])
        self.assertEqual(result["status"], "infeasible")
        self.assertIsNone(result["ba_bounds"])
        self.assertIsNone(result["decisions"])


if __name__ == "__main__":
    unittest.main()
