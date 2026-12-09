"""Data-independent regression tests for the numerical core."""
import itertools
import unittest

import numpy as np
from scipy.stats import rankdata

from rankcert import (exact_bounds, dp_bounds, box_bounds, chain_bounds, gap_bound,
                      ba_bounds, calls, checked_cutoff_interval, certify_cohort)


class NumericalCoreTests(unittest.TestCase):
    def test_solvers_agree_and_box_contains(self):
        rng = np.random.default_rng(20261209)
        for n in (1, 2, 6, 25, 100):
            for i in range(100):
                w = rng.integers(-5, 6, n) if i % 2 else rng.normal(size=n)
                x = rng.integers(0, max(2, n // 3), n).astype(float)
                score = w @ rankdata(x) / n + 0.125
                x[rng.choice(n, i % (n + 1), replace=False)] = np.nan
                lo, hi = exact_bounds(w, x, 0.125)
                np.testing.assert_allclose([lo, hi], dp_bounds(w, x, 0.125), atol=1e-10)
                np.testing.assert_allclose([lo, hi], chain_bounds(w, x, 0.125), atol=1e-10)
                bl, bh = box_bounds(w, x, 0.125)
                self.assertLessEqual(bl, lo + 1e-10)
                self.assertLessEqual(hi, bh + 1e-10)
                self.assertLessEqual(lo, score + 1e-10)
                self.assertLessEqual(score, hi + 1e-10)

    def test_exhaustive_small_rank_completions(self):
        rng = np.random.default_rng(29)
        for _ in range(80):
            w = rng.integers(-4, 5, 5)
            x = rng.integers(0, 3, 5).astype(float)
            ix = rng.choice(5, 2, replace=False)
            x[ix] = np.nan
            vals = []
            for v in itertools.product(np.arange(-1, 3.25, .25), repeat=2):
                row = x.copy(); row[ix] = v
                vals.append(w @ rankdata(row) / len(w))
            np.testing.assert_allclose(exact_bounds(w, x), [min(vals), max(vals)], atol=1e-10)

    def test_unsigned_weights_and_ties(self):
        w = np.array([1, 5, 2], dtype=np.uint64)
        x = [0, np.nan, 0]
        for fn in (exact_bounds, dp_bounds, chain_bounds, box_bounds):
            np.testing.assert_allclose(fn(w, x), fn(w.astype(float), x))

    def test_shared_sweep_against_enumeration(self):
        rng = np.random.default_rng(131)
        for _ in range(200):
            n = int(rng.integers(3, 7)); p = int(rng.integers(1, n))
            y = np.arange(n) < p
            sets = [sorted(set(rng.integers(-3, 4, 3))) for _ in y]
            z = [(min(s), max(s)) for s in sets]
            a, b = sorted(rng.integers(-4, 5, 2))
            ts = sorted({a, b, *[v for s in sets for v in s if a <= v <= b]})
            scores = []
            for v in itertools.product(*sets):
                for t in ts:
                    pred = np.array(v) > t
                    scores.append(((pred & y).sum()/p + (~pred & ~y).sum()/(n-p))/2)
            exact, outer = ba_bounds(y, z, (a, b))
            np.testing.assert_allclose(exact, [min(scores), max(scores)])
            self.assertLessEqual(outer[0], exact[0])
            self.assertLessEqual(exact[1], outer[1])

    def test_gap_status_and_cohort(self):
        w = [1, 0]; refs = [[0, np.nan]]; x = [[0, 1], [1, 0]]; y = [0, 1]
        self.assertEqual(gap_bound(w, refs[0]), 0.5)
        self.assertEqual(checked_cutoff_interval([[.5, 1]], [0, .5], [.5])[1], 'exact')
        exact = certify_cohort(w, 0, refs, [0, .5], x, y)
        outer = certify_cohort(w, 0, refs, [0, .1], x, y)
        impossible = certify_cohort(w, 0, x, [0, .1], x, y)
        self.assertEqual(exact['status'], 'exact')
        self.assertEqual(outer['status'], 'outer_only')
        self.assertEqual(impossible['status'], 'infeasible')
        self.assertIsNone(impossible['ba_bounds'])
        self.assertEqual(outer['cutoff'], (.4, 1.))

    def test_invalid_inputs_and_boundary(self):
        for fn in (exact_bounds, dp_bounds, chain_bounds, box_bounds, gap_bound):
            with self.assertRaises(ValueError): fn([1, 2], [0, np.inf])
            with self.assertRaises(ValueError): fn([1], [0, 1])
        with self.assertRaises(ValueError): ba_bounds([-1, 1], [[0, 0], [1, 1]], (0, 0))
        with self.assertRaises(ValueError): calls([[0, 1]], (0, 0), -1)
        np.testing.assert_array_equal(calls([[0, 0], [-1, -1], [1, 1]], (0, 0)), [0, -1, 1])
        self.assertEqual(ba_bounds([1, 0], [[0, 0], [0, 0]], (0, 0)), ((.5, .5), (.5, .5)))


if __name__ == '__main__':
    unittest.main()
