"""Independent weak-order and threshold-cell oracle for the joint certificate."""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from random import Random
import unittest

from rankcert.rational import certify_cohort


@lru_cache(None)
def _orders(p):
    return tuple(v for v in product(range(p), repeat=p)
                 if set(v) == set(range(max(v) + 1)))


def _cmp(a, b):
    return (a > b) - (a < b)


def _scores(w, x, bias):
    p = len(w)
    known = [i for i, v in enumerate(x) if v is not None]
    out = set()
    for order in _orders(p):
        if any(_cmp(x[i], x[j]) != _cmp(order[i], order[j])
               for i in known for j in known):
            continue
        ranks = [1 + sum(t < z for t in order) +
                 F(sum(t == z for t in order) - 1, 2) for z in order]
        out.add(bias + sum(a * b for a, b in zip(w, ranks)) / p)
    return sorted(out)


def _ba(y, s, t):
    return (F(sum(v > t for c, v in zip(y, s) if c), sum(y)) +
            F(sum(v <= t for c, v in zip(y, s) if not c), len(y) - sum(y))) / 2


class JointCohortOracle(unittest.TestCase):
    def test_reference_union_and_joint_ba(self):
        rng = Random(20261211)
        statuses = set()
        for _ in range(300):
            p = rng.randint(1, 3)
            w = [F(rng.randint(-4, 4), rng.randint(1, 3)) for _ in range(p)]
            b = F(rng.randint(-2, 2), 5)
            ref = [[rng.choice([None, None, -1, 0, 1]) for _ in range(p)]
                   for _ in range(rng.randint(1, 2))]
            x = [[rng.choice([None, None, -1, 0, 1]) for _ in range(p)]
                 for _ in range(3)]
            y = [0, 1, rng.choice([0, 1])]
            a = F(rng.randint(-6, 6), 3)
            z = a + F(rng.randint(0, 8), 4)
            rs = [_scores(w, r, b) for r in ref]
            xs = [_scores(w, r, b) for r in x]
            intervals = [[(s - z, s - a) for s in row] for row in rs]
            edges = sorted({v for row in intervals for pair in row for v in pair}
                           | {v for row in xs for v in row})
            probes = sorted(set(edges) | {(u + v) / 2 for u, v in zip(edges, edges[1:])})
            feasible = {t for t in probes if all(any(l <= t <= u for l, u in row)
                                                  for row in intervals)}
            result = certify_cohort(w, b, ref, [a, z], x, y)
            status = result['status']
            statuses.add(status)
            lo, hi = result['cutoff']
            if status == 'infeasible':
                self.assertFalse(feasible)
                continue
            if status == 'exact':
                self.assertTrue(feasible)
                self.assertEqual({t for t in probes if lo <= t <= hi}, feasible)
            else:
                self.assertTrue(all(lo <= t <= hi for t in feasible))
            if not feasible:
                continue
            vals = [_ba(y, s, t) for t in feasible for s in product(*xs)]
            low, high = result['ba_bounds']
            self.assertTrue(low <= min(vals) <= max(vals) <= high)
            if status == 'exact':
                self.assertEqual((low, high), (min(vals), max(vals)))
            for row, d in zip(xs, result['decisions']):
                outcomes = {s > t for s in row for t in feasible}
                if d:
                    self.assertEqual(outcomes, {d == 1})
                elif status == 'exact':
                    self.assertEqual(outcomes, {False, True})
        self.assertEqual(statuses, {'exact', 'outer_only', 'infeasible'})

    def test_nonempty_outer_can_be_infeasible(self):
        w = [-2, -2, -1]
        ref = [[0, 0, None], [0, 1, 0]]
        s, t = (_scores(w, r, F(0)) for r in ref)
        self.assertFalse(set(s) & set(t))
        report = certify_cohort(w, 0, ref, [0, 0], [[0, 1, 0], [1, 0, 0]], [0, 1])
        self.assertEqual(report['status'], 'outer_only')
        self.assertEqual(report['cutoff'], (F(-7, 2), F(-7, 2)))


if __name__ == '__main__':
    unittest.main()
