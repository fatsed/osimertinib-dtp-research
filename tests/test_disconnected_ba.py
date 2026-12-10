import itertools
import random
import unittest
from fractions import Fraction as Q
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'research' / 'rank_completion'))
from disconnected_ba import disconnected_ba_bounds


def oracle(y, scores, union):
    if not union:
        return None
    points = sorted(set(t for s in scores for t in s) | {t for interval in union for t in interval})
    candidates = points + [(a+b)/Q(2) for a,b in zip(points, points[1:])]
    p = sum(y); n = len(y)-p
    values = []
    for t in candidates:
        if any(a <= t <= b for a,b in union):
            for completion in itertools.product(*scores):
                tp = sum(z == 1 and s > t for z,s in zip(y, completion))
                tn = sum(z == 0 and s <= t for z,s in zip(y, completion))
                values.append((Q(tp,2*p)+Q(tn,2*n), t))
    return min(v for v,t in values), max(v for v,t in values)


class DisconnectedBATest(unittest.TestCase):
    def test_gap_and_endpoints(self):
        self.assertEqual(disconnected_ba_bounds([1,0], [(2,2),(1,1)], [(0,0),(3,3)]), ((Q(1,2),Q(1,2)),(0,0)))
        self.assertEqual(disconnected_ba_bounds([1,0], [(2,2),(1,1)], [(1,1)]), ((Q(1),Q(1)),(1,1)))
        self.assertEqual(disconnected_ba_bounds([1,0], [(2,2),(1,1)], [(2,2)]), ((Q(1,2),Q(1,2)),(2,2)))
        self.assertEqual(disconnected_ba_bounds([1,0], [(1,1),(2,2)], [(0,0),(3,3)])[0], (Q(1,2),Q(1,2)))
        self.assertIsNone(disconnected_ba_bounds([1,0], [(0,1),(0,1)], []))

    def test_validation(self):
        for y,b,u in [([1,1],[(0,1)]*2,[(0,1)]),([1,0],[(0.0,1)]*2,[(0,1)]),([1,0],[(0,1)]*2,[(0,1),(1,2)]),([1,0],[(1,0)]*2,[(0,1)])]:
            with self.assertRaises(ValueError):
                disconnected_ba_bounds(y,b,u)

    def test_cartesian_oracle(self):
        rng = random.Random(20261209)
        strict_low = strict_high = disconnected = empty = 0
        for _ in range(1000):
            count = rng.randint(2,6)
            y = [0,1]+[rng.randrange(2) for _ in range(count-2)]
            rng.shuffle(y)
            scores = [tuple(sorted({Q(rng.randint(-8,8),rng.choice((1,2,3))) for _ in range(rng.randint(1,3))})) for _ in y]
            ends = sorted({Q(rng.randint(-12,12),2) for _ in range(rng.randrange(9))})
            union = []
            for i in range(0,len(ends),2):
                union.append((ends[i], ends[i+1] if i+1<len(ends) else ends[i]))
            bounds = [(min(s),max(s)) for s in scores]
            expected = oracle(y,scores,union)
            actual = disconnected_ba_bounds(y,bounds,union)
            if not union:
                self.assertIsNone(actual); empty += 1; continue
            self.assertEqual(actual[0], expected)
            for value, t, which in zip(actual[0],actual[1],(0,1)):
                self.assertTrue(any(a<=t<=b for a,b in union))
                self.assertEqual(oracle(y,scores,[(t,t)])[which],value)
            hull = disconnected_ba_bounds(y,bounds,[(union[0][0],union[-1][1])])[0]
            self.assertGreaterEqual(actual[0][0],hull[0]); self.assertLessEqual(actual[0][1],hull[1])
            strict_low += actual[0][0]>hull[0]; strict_high += actual[0][1]<hull[1]; disconnected += len(union)>1
        print('BA oracle cases=1000 empty=%d disconnected=%d strict_lower=%d strict_upper=%d' % (empty,disconnected,strict_low,strict_high))

if __name__ == '__main__': unittest.main()
