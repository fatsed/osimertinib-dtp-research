import itertools
import random
import unittest
from fractions import Fraction as F
from rankcert.rational import rank_bounds, half_gap_bound, balanced_accuracy_bounds, certify_cohort


def attainable(w, x):
    p = len(w)
    known = [(i, j) for i in range(p) for j in range(i) if x[i] is not None and x[j] is not None]
    out = set()
    # Enumerate dense weak-order labels, not solver interleavings.
    for r in itertools.product(range(p), repeat=p):
        if set(r) != set(range(max(r) + 1)):
            continue
        if any((r[i] > r[j]) - (r[i] < r[j]) != (x[i] > x[j]) - (x[i] < x[j]) for i, j in known):
            continue
        out.add(sum(F(w[i]) * F(2 * sum(t < r[i] for t in r) + r.count(r[i]) + 1, 2 * p) for i in range(p)))
    return sorted(out)


class ExactArithmeticTests(unittest.TestCase):
    def test_cancellation_and_input_semantics(self):
        self.assertEqual(rank_bounds([2**54, 1, -2**54], [0, 0, 0], -0.25), (F(5, 12),) * 2)
        self.assertEqual(rank_bounds([0.1], [0]), (F.from_float(0.1),) * 2)
        self.assertEqual(rank_bounds([1, 0], [0, float('nan')]), (F(1, 2), F(1)))
        for bad in [float('inf'), float('nan'), True, '0.1']:
            with self.assertRaises(ValueError):
                rank_bounds([bad], [0])
        with self.assertRaises(ValueError):
            rank_bounds([1], [float('inf')])

    def test_weak_order_oracle(self):
        rng = random.Random(20261210)
        cases = [([1, 0], [0, None]), ([1, -1], [None, None]), ([1, 2], [0, 0])]
        for _ in range(120):
            p = rng.randint(1, 5)
            cases.append(([F(rng.randint(-9, 9), rng.randint(1, 4)) for _ in range(p)],
                          [rng.choice([None, 0, 1, 2]) for _ in range(p)]))
        for w, x in cases:
            s = attainable(w, x)
            self.assertEqual(rank_bounds(w, x), (s[0], s[-1]))
            self.assertLessEqual(max((b-a for a, b in zip(s, s[1:])), default=0), half_gap_bound(w, x))
        self.assertEqual(half_gap_bound([1, 0], [0, None]), F(1, 4))

    def test_ba_oracle(self):
        rng = random.Random(812)
        for _ in range(200):
            p = rng.randint(2, 6)
            y = [0, 1] + [rng.randrange(2) for _ in range(p-2)]
            s = [sorted(set(F(rng.randrange(-8, 9), 3) for _ in range(3))) for _ in y]
            a, b = sorted([F(rng.randrange(-8, 9), 3) for _ in range(2)])
            cut = sorted({a, b} | {t for q in s for t in q if a <= t <= b})
            values = [F(sum(yi == 1 and v > t for yi, v in zip(y, z)), 2*sum(y)) +
                      F(sum(yi == 0 and v <= t for yi, v in zip(y, z)), 2*(p-sum(y)))
                      for z in itertools.product(*s) for t in cut]
            self.assertEqual(balanced_accuracy_bounds(y, [(q[0], q[-1]) for q in s], (a, b)), (min(values), max(values)))

    def test_cohort_status_and_boundary(self):
        args = ([1, 0], 0, [[0, None]])
        x, y = [[0, 1], [1, 0]], [0, 1]
        self.assertEqual(certify_cohort(*args, (0, F(1, 4)), x, y)['status'], 'exact')
        self.assertEqual(certify_cohort(*args, (0, F(1, 10)), x, y)['status'], 'outer_only')
        r = certify_cohort([1, 0], 0, [[0, 1]], (0, 0), x, y)
        self.assertEqual(r['decisions'], [-1, 1])
        self.assertEqual(r['ba_bounds'], (F(1), F(1)))
        r = certify_cohort([1, 0], 0, x, (0, 0), x, y)
        self.assertEqual(r['status'], 'infeasible')
        self.assertIsNone(r['ba_bounds'])


if __name__ == '__main__':
    unittest.main()
