"""Boundary regressions for the reviewed tie-aware sufficient condition."""
import unittest
from fractions import Fraction as F
from rankcert.rational import half_gap_bound, rank_bounds, certify_cohort
from test_rational import attainable


def union(scores, width):
    out = []
    for s in scores:
        lo, hi = s - width, s
        if out and lo <= out[-1][1]:
            out[-1] = (out[-1][0], hi)
        else:
            out.append((lo, hi))
    return out


class TieAwareBoundaryTests(unittest.TestCase):
    def test_tight_factor_and_closed_boundary(self):
        w, x = [1, 0], [0, None]
        s = attainable(w, x)
        self.assertEqual(s, [F(1, 2), F(3, 4), F(1)])
        self.assertEqual(half_gap_bound(w, x), F(1, 4))
        self.assertEqual(union(s, F(1, 4)), [(F(1, 4), F(1))])
        self.assertEqual(len(union(s, F(1, 10))), 3)
        self.assertEqual(len(union([s[0], s[-1]], F(1, 4))), 2)

    def test_sufficient_not_necessary(self):
        w, x = [0, 1, 3], [None] * 3
        s = attainable(w, x)
        self.assertEqual(max(b-a for a, b in zip(s, s[1:])), F(1, 3))
        self.assertEqual(half_gap_bound(w, x), F(1, 2))
        self.assertEqual(union(s, F(1, 3)), [(F(4, 3), F(11, 3))])
        report = certify_cohort(w, 0, [x], (0, F(1, 3)),
                                [[0, 1, 2], [2, 1, 0]], [0, 1])
        self.assertEqual(report['status'], 'outer_only')
        self.assertEqual(report['cutoff'], union(s, F(1, 3))[0])

    def test_unequal_observed_block(self):
        w, x = [2, -1, 3], [0, 0, None]
        s = attainable(w, x)
        self.assertEqual(s, [F(11, 6), F(8, 3), F(7, 2)])
        self.assertEqual(s[1], (s[0]+s[-1])/2)
        self.assertEqual(half_gap_bound(w, x), F(5, 6))
        self.assertEqual(rank_bounds(w, x), (s[0], s[-1]))
        self.assertEqual(union(s, F(5, 6)), [(F(1), F(7, 2))])

    def test_point_envelope(self):
        for w, x in [([2, -1], [0, 1]), ([1, 1], [None, None])]:
            s = attainable(w, x)
            self.assertEqual(len(s), 1)
            self.assertEqual(half_gap_bound(w, x), 0)
            self.assertEqual(union(s, F(0)), [(s[0], s[0])])


if __name__ == '__main__':
    unittest.main()
