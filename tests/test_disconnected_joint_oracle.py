"""Independent cross-check of the research-only disconnected certificate."""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from pathlib import Path
from random import Random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'research' / 'rank_completion'))
from disconnected_threshold import feasible_union, intersect
from disconnected_ba import disconnected_ba_bounds
from threshold_successor import Reference, shared_next, cell_ba


@lru_cache(None)
def orders(p):
    return tuple(r for r in product(range(p), repeat=p)
                 if set(r) == set(range(max(r) + 1)))


def scores(w, x):
    known = [i for i, v in enumerate(x) if v is not None]
    sign = lambda a, b: (a > b) - (a < b)
    return sorted({sum(w[i] * (1 + r.count(r[i]) + 2 * sum(v < r[i] for v in r))
                       for i in range(len(w))) for r in orders(len(w))
                   if all(sign(x[i], x[j]) == sign(r[i], r[j])
                          for i in known for j in known)})


def ba_values(y, scores, t):
    # Enumerate distinct decision tuples instead of redundant score tuples.
    for d in product(*({v > t for v in row} for row in scores)):
        yield F(sum(c and v for c, v in zip(y, d)), 2 * sum(y)) + F(
            sum(not c and not v for c, v in zip(y, d)), 2 * (len(y) - sum(y)))


class DisconnectedJointOracle(unittest.TestCase):
    def test_cross_solver_certificate(self):
        rng = Random(20261212)
        disconnected = empty = queries = 0
        for k in range(300):
            p = rng.randint(1, 4)
            w = [rng.randint(-4, 4) for _ in range(p)]
            x = lambda: [rng.choice([None, None, 0, 1]) for _ in w]
            a = F(rng.randint(-6, 6), 3)
            b = a + F(rng.randint(0, 9), 3)
            refs = [x() for _ in range(rng.randint(1, 3))]
            ss = [scores(w, r) for r in refs]
            # Scale by 3 for the integer DP; retain rational cutoffs for successor.
            unions = [feasible_union([3 * t for t in w], r, int(3*a), int(3*b)) for r in refs]
            joint = unions[0]
            for u in unions[1:]:
                joint = intersect(joint, u)
            joint = tuple((F(l, 3), F(u, 3)) for l, u in joint)
            rs = [Reference(w, r, a, b) for r in refs]
            ev = [scores(w, x()) for _ in range(3)]
            y = [0, 1, rng.randrange(2)]
            bounds = [(s[0], s[-1]) for s in ev]
            endpoints = sorted({s-v for row in ss for s in row for v in (a,b)} |
                               {F(s) for row in ev for s in row})
            probes = sorted(set(endpoints) | {(F(l)+F(u))/2 for l,u in zip(endpoints,endpoints[1:])})
            feasible = lambda t: all(any(s-b <= t <= s-a for s in row) for row in ss)
            actual = [t for t in probes if feasible(t)]
            self.assertEqual(actual, [t for t in probes if any(l <= t <= u for l,u in joint)], k)
            disconnected += len(joint) > 1
            empty += not joint
            for t in probes[::max(1,len(probes)//8)]:
                expected = min((u for u in actual if u >= t), default=None)
                self.assertEqual(shared_next(rs, t, endpoints[-1]), expected, k)
                queries += 1
            vals = [v for t in actual for v in ba_values(y, ev, t)]
            expected = (min(vals), max(vals)) if vals else None
            for result in (disconnected_ba_bounds(y, bounds, joint), cell_ba(y, bounds, rs)):
                self.assertEqual(None if result is None else result[0], expected, k)
                if result is not None:
                    for i, (value, t) in enumerate(zip(*result)):
                        self.assertTrue(feasible(t), k)
                        observed = list(ba_values(y, ev, t))
                        self.assertEqual(value, (min, max)[i](observed), k)
        self.assertGreater(disconnected, 0)
        self.assertGreater(empty, 0)
        print(f'joint oracle: 300 cohorts; {disconnected} disconnected; {empty} empty; {queries} successor queries')


if __name__ == '__main__':
    unittest.main()
