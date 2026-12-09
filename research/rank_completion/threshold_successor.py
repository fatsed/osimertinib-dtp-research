"""Research-only exact successor and cell-based BA, integer score numerators.

Reference offsets and evaluation bounds must share units; use Fraction
for rational endpoints. No float rounding, no joint completion constraints.
"""
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from itertools import product
from math import ceil


def rational(x):
    if type(x) is not int and not isinstance(x, Fraction):
        raise ValueError('expected int or Fraction')
    return x


class Reference:
    def __init__(self, w, x, a, b):
        if not w or len(w) != len(x) or any(type(t) is not int for t in w) or any(v is not None and type(v) is not int for v in x):
            raise ValueError('expected integer weights and ordered integer observations or None')
        self.a, self.b = rational(a), rational(b)
        if a > b:
            raise ValueError('invalid source interval')
        observed, missing = {}, Counter()
        for t, v in zip(w, x):
            if v is None:
                missing[t] += 1
            else:
                n, s = observed.get(v, (0, 0))
                observed[v] = n+1, s+t
        self.blocks = tuple(observed[v] for v in sorted(observed))
        self.weights = tuple(sorted(missing))
        self.root = tuple(missing[t] for t in self.weights)
        self.p = len(w)
        self.suffix_sizes = [sum(n for n,s in self.blocks[i:]) for i in range(len(self.blocks)+1)]
        self.bounds = lru_cache(None)(self._bounds)
        self.visits = 0
        self.lo, self.hi = self.bounds(0, self.root)
        # Half-J in doubled-rank numerator units, not normalized score units.
        m = self.weights
        self.gap = max([0, m[-1]-m[0]] + [abs(n*t-s) for n,s in self.blocks for t in (m[0],m[-1])]) if m else 0
        self.connected = b-a >= self.gap

    def _bounds(self, i, remaining):
        pos = self.p-self.suffix_sizes[i]-sum(remaining)
        missing = [t for t,n in zip(self.weights,remaining) for _ in range(n)]
        def lower(sign):
            z = sorted((sign*t for t in missing), reverse=True)
            base = sum(2*(pos+j+1)*t for j,t in enumerate(z))
            off = pos+len(z)
            prefixes = [(0,0)]
            for n,s in self.blocks[i:]:
                base += (2*off+n+1)*sign*s
                off += n
                k,c = prefixes[-1]
                prefixes.append((k+n,c+sign*s))
            return base + sum(2*min(k*t-c for k,c in prefixes) for t in z)
        return lower(1), -lower(-1)

    def children(self, i, remaining):
        pos = self.p-self.suffix_sizes[i]-sum(remaining)
        for take in product(*(range(n+1) for n in remaining)):
            size = sum(take)
            weight = sum(t*n for t,n in zip(self.weights,take))
            rest = tuple(n-d for n,d in zip(remaining,take))
            if size:
                yield i, rest, (2*pos+size+1)*weight
            if i < len(self.blocks):
                n,s = self.blocks[i]
                yield i+1, rest, (2*pos+size+n+1)*(weight+s)

    def next(self, t):
        """Least feasible offset >= t, or None. Does not build a score union."""
        rational(t)
        if t > self.hi-self.a:
            return None
        if self.connected or t <= self.lo-self.b:
            return max(t,self.lo-self.b)
        target = ceil(t+self.a)
        @lru_cache(None)
        def find(i, remaining, q):
            self.visits += 1
            lo,hi = self.bounds(i,remaining)
            if hi < q:
                return None
            if lo >= q:
                return lo
            best = None
            for j,rest,d in self.children(i,remaining):
                l,h = self.bounds(j,rest)
                if d+h < q or (best is not None and max(q,d+l) >= best):
                    continue
                v = find(j,rest,q-d)
                if v is not None:
                    best = d+v if best is None else min(best,d+v)
                    if best == q:
                        break
            return best
        s = find(0,self.root,target)
        return None if s is None else max(t,s-self.b)


def shared_next(refs, t, upper, closed=True):
    """Least common feasible offset in [t,upper] (or [t,upper))."""
    if not refs:
        raise ValueError('at least one reference required')
    while t < upper or (closed and t == upper):
        for ref in refs:
            v = ref.next(t)
            if v is None:
                return None
            if v > t:
                t = v
                break
        else:
            return t
    return None


def cell_ba(labels, bounds, refs):
    """Return exact BA extrema and cutoff witnesses, or None if infeasible."""
    if not refs or len(labels) != len(bounds) or any(type(y) is not int or y not in (0,1) for y in labels) or not 0 < sum(labels) < len(labels):
        raise ValueError('both binary classes, bounds, and references required')
    for l,u in bounds:
        if rational(l) > rational(u):
            raise ValueError('invalid evaluation bounds')
    a = max(r.lo-r.b for r in refs)
    b = min(r.hi-r.a for r in refs)
    if a > b:
        return None
    points = sorted({a,b} | {v for z in bounds for v in z if a < v < b})
    p,n = sum(labels),len(labels)-sum(labels)
    low,high = None,None
    for i,t in enumerate(points):
        w = shared_next(refs,t,points[i+1] if i+1<len(points) else t,i+1==len(points))
        if w is None:
            continue
        l = Fraction(sum(y==1 and s>w for y,(s,u) in zip(labels,bounds)),2*p)+Fraction(sum(y==0 and u<=w for y,(s,u) in zip(labels,bounds)),2*n)
        h = Fraction(sum(y==1 and u>w for y,(s,u) in zip(labels,bounds)),2*p)+Fraction(sum(y==0 and s<=w for y,(s,u) in zip(labels,bounds)),2*n)
        if low is None or l<low[0]:
            low=(l,w)
        if high is None or h>high[0]:
            high=(h,w)
    return None if low is None else ((low[0],high[0]),(low[1],high[1]))
