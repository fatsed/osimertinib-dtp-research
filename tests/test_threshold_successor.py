import itertools
import random
import unittest
from fractions import Fraction as Q
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research" / "rank_completion"))
from threshold_successor import Reference, shared_next, cell_ba


def compatible_scores(w,x):
    blocks = tuple(tuple(i for i,v in enumerate(x) if v==u) for u in sorted({v for v in x if v is not None}))
    missing = tuple(i for i,v in enumerate(x) if v is None)
    def rec(i, rem, pos, value):
        if i==len(blocks) and not rem:
            yield value
            return
        for k in range(len(rem)+1):
            for sub in itertools.combinations(rem,k):
                rest=tuple(j for j in rem if j not in sub)
                for block, nxt in ((sub,i),(sub+blocks[i],i+1)) if i<len(blocks) else ((sub,i),):
                    if block:
                        yield from rec(nxt,rest,pos+len(block),value+(2*pos+len(block)+1)*sum(w[j] for j in block))
    return list(rec(0,missing,0,0))


def next_oracle(scores,a,b,t):
    return min((max(t,s-b) for s in scores if s-a>=t),default=None)


def ba_oracle(y, scores, references):
    pts=sorted({s for z in scores for s in z} | {s-v for ss,a,b in references for s in ss for v in (a,b)})
    candidates=pts+[(a+b)/Q(2) for a,b in zip(pts,pts[1:])]
    out=[]
    for t in candidates:
        if all(any(s-b<=t<=s-a for s in ss) for ss,a,b in references):
            for ss in itertools.product(*scores):
                out.append(Q(sum(z==1 and s>t for z,s in zip(y,ss)),2*sum(y))+Q(sum(z==0 and s<=t for z,s in zip(y,ss)),2*(len(y)-sum(y))))
    return (min(out),max(out)) if out else None


class Tests(unittest.TestCase):
    def test_successor(self):
        rng=random.Random(20261210)
        completions=queries=connected=0
        for _ in range(240):
            p=rng.randrange(1,7)
            w=[rng.randrange(-4,5) for _ in range(p)]
            x=[None if rng.random()<.6 else rng.randrange(3) for _ in w]
            a=Q(rng.randrange(-4,5),2); b=a+Q(rng.randrange(9),2)
            ss=compatible_scores(w,x); completions+=len(ss)
            r=Reference(w,x,a,b); connected+=r.connected
            self.assertEqual((r.lo,r.hi),(min(ss),max(ss)))
            ts=[Q(min(ss))-b-1,Q(max(ss))-a+1]+[Q(rng.randrange(2*min(ss)-12,2*max(ss)+13),2) for _ in range(12)]
            for t in ts:
                self.assertEqual(r.next(t),next_oracle(ss,a,b,t),(w,x,a,b,t))
                queries+=1
        print('successor cases=240 completions=%d queries=%d connected=%d'%(completions,queries,connected))

    def test_joint_ba(self):
        rng=random.Random(20261211)
        feasible=0
        for _ in range(250):
            p=rng.randrange(1,5); w=[rng.randrange(-4,5) for _ in range(p)]
            refs=[]; raw=[]
            a=Q(rng.randrange(-4,5),2); b=a+Q(rng.randrange(8),2)
            for j in range(rng.randrange(1,4)):
                x=[None if rng.random()<.65 else rng.randrange(3) for _ in w]
                refs.append(Reference(w,x,a,b)); raw.append((set(compatible_scores(w,x)),a,b))
            y=[0,1, rng.randrange(2)]
            scores=[sorted({Q(rng.randrange(-20,21),2) for _ in range(3)}) for _ in y]
            actual=cell_ba(y,[(s[0],s[-1]) for s in scores],refs)
            expected=ba_oracle(y,scores,raw)
            self.assertEqual(None if actual is None else actual[0],expected)
            if actual is not None:
                feasible+=1
                for t in actual[1]:
                    self.assertTrue(all(any(s-b<=t<=s-a for s in ss) for ss,a,b in raw))
        print('joint BA cases=250 feasible=%d infeasible=%d'%(feasible,250-feasible))

    def test_boundaries(self):
        r=Reference([1,0],[0,None],0,0)
        self.assertEqual(r.next(Q(5,2)),3)
        self.assertIsNone(shared_next([r],Q(5,2),3,False))
        self.assertEqual(shared_next([r],Q(5,2),3,True),3)
        self.assertEqual(cell_ba([1,0],[(3,3),(2,2)],[r])[0],(Q(1,2),Q(1)))
        self.assertEqual(Reference([0]*20,[None]*20,0,0).next(0),0)
        with self.assertRaises(ValueError):
            r.next(0.5)

if __name__=='__main__': unittest.main()
