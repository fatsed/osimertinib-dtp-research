import itertools
import random
import time
import unittest
from functools import lru_cache
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research" / "rank_completion"))
from disconnected_threshold import feasible_union, intersect


@lru_cache(None)
def partitions(p):
    if p == 0:
        return ((),)
    out = []
    for blocks in partitions(p - 1):
        for j in range(len(blocks) + 1):
            out.append(blocks[:j] + ((p - 1,),) + blocks[j:])
        for j in range(len(blocks)):
            out.append(blocks[:j] + (blocks[j] + (p - 1,),) + blocks[j+1:])
    return tuple(out)


def scores(w, x):
    known = [i for i,v in enumerate(x) if v is not None]
    constraints = [(i,j,(x[i]>x[j])-(x[i]<x[j])) for i in known for j in known if i<j]
    values = set(); n = 0
    for blocks in partitions(len(w)):
        pos = [0]*len(w); offset = 0; value = 0
        for j,block in enumerate(blocks):
            for i in block: pos[i] = j
            value += sum(w[i] for i in block)*(2*offset+len(block)+1)
            offset += len(block)
        if any((pos[i]>pos[j])-(pos[i]<pos[j]) != s for i,j,s in constraints):
            continue
        values.add(value); n += 1
    return sorted(values), n


def oracle(w,x,a,b):
    ss, n = scores(w,x)
    # Independent coverage via sorted distinct scores, not DP merge routine.
    out=[]
    for s in ss:
        if out and s-b <= out[-1][1]:
            out[-1]=(out[-1][0], s-a)
        else:
            out.append((s-b,s-a))
    return tuple(out), n


class DisconnectedTest(unittest.TestCase):
    def test_examples(self):
        self.assertEqual(feasible_union([1,0],[0,None],0,0),((2,2),(3,3),(4,4)))
        self.assertEqual(feasible_union([2,0],[0,None],0,1),((3,4),(5,6),(7,8)))
        self.assertEqual(feasible_union([2,0],[0,None],0,2),((2,8),))
        self.assertEqual(feasible_union([0,0],[None,None],-3,4),((-4,3),))
        self.assertEqual(intersect(((0,1),(3,4)),((1,3),)),((1,1),(3,3)))
        self.assertEqual(intersect(((0,1),),((2,3),)),())

    def test_random_oracle(self):
        rng=random.Random(41072)
        ncases=0; completions=0; disconnected=0; started=time.perf_counter()
        for _ in range(240):
            p=rng.randint(1,7)
            w=[rng.randint(-8,8) for _ in range(p)]
            x=[None if rng.random()<.55 else rng.randrange(3) for _ in w]
            a=rng.randint(-5,5); b=a+rng.randrange(14)
            expected,n=oracle(w,x,a,b)
            self.assertEqual(feasible_union(w,x,a,b),expected,(w,x,a,b))
            completions+=n; ncases+=1; disconnected+=len(expected)>1
        print('oracle cases',ncases,'completions',completions,'disconnected',disconnected,'seconds',round(time.perf_counter()-started,3))

    def test_exhaustive_rank_labels(self):
        # Independent small oracle: enumerate assignments to contiguous rank labels.
        count=0
        for p in range(1,5):
            all_orders=[r for r in itertools.product(range(p),repeat=p) if set(r)==set(range(max(r)+1))]
            for w in itertools.product((-1,1),repeat=p):
                for x in itertools.product((None,0,1),repeat=p):
                    vals=set()
                    for r in all_orders:
                        if any((r[i]>r[j])-(r[i]<r[j]) != (x[i]>x[j])-(x[i]<x[j]) for i in range(p) for j in range(i) if x[i] is not None and x[j] is not None):continue
                        vals.add(sum(t*(2*sum(z<r[i] for z in r)+sum(z==r[i] for z in r)+1) for i,t in enumerate(w)))
                    self.assertEqual(feasible_union(w,x,0,0),tuple((s,s) for s in sorted(vals)))
                    count+=1
        print('exhaustive rank-label cases',count)

if __name__=='__main__': unittest.main()
