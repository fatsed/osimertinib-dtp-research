"""Exploratory exact-integer audit of tie-midpoint gap bound; no biological data."""
from functools import lru_cache
from random import Random
import json

@lru_cache(None)
def partitions(p):
    if p == 0: return ((),)
    out=[]
    for blocks in partitions(p-1):
        for j in range(len(blocks)+1):
            out.append(blocks[:j]+((p-1,),)+blocks[j:])
        for j in range(len(blocks)):
            out.append(blocks[:j]+(blocks[j]+(p-1,),)+blocks[j+1:])
    return tuple(out)

def scores(w,x):
    p=len(w); known=[i for i,v in enumerate(x) if v is not None]
    constraints=[(i,j,(x[i]>x[j])-(x[i]<x[j])) for i in known for j in known if i<j]
    vals=set(); strict=set(); admissible=0
    for blocks in partitions(p):
        pos=[0]*p
        for j,block in enumerate(blocks):
            for i in block: pos[i]=j
        if any((pos[i]>pos[j])-(pos[i]<pos[j])!=s for i,j,s in constraints): continue
        admissible+=1; offset=0; score=0
        for block in blocks:
            score+=sum(w[i] for i in block)*(2*offset+len(block)+1)
            offset+=len(block)
        vals.add(score)
        if all(len(block)==1 or all(x[i] is not None for i in block) for block in blocks): strict.add(score)
    return sorted(vals),strict,admissible

def gap_numerator(w,x):
    m=[w[i] for i,v in enumerate(x) if v is None]
    if not m:return 0
    d=max(m)-min(m)
    for v in set(x)-{None}:
        z=[w[i] for i,y in enumerate(x) if y==v]
        d=max(d,*(abs(len(z)*t-sum(z)) for t in (min(m),max(m))))
    return d

def run():
    rng=Random(20261209)
    cases=[([1,0],[0,None]),([0,1],[None,None]),([1,1],[None,None]),([2,-1,3],[0,0,None]),([1,-1],[0,1])]
    for i in range(400):
        p=rng.randrange(2,8)
        w=[rng.randrange(-9,10) for _ in range(p)]
        k=rng.randrange(p+1); miss=set(rng.sample(range(p),k))
        x=[None if j in miss else rng.randrange(3) for j in range(p)]
        cases.append((w,x))
    report=dict(cases=len(cases),all_missing=0,no_missing=0,observed_ties=0,nonzero_J=0,strict_improvement_cases_at_new_boundary=0,half_bound_tight_cases=0,admissible_weak_completions_checked=0,failures=0)
    for w,x in cases:
        s,strict,n=scores(w,x);d=gap_numerator(w,x)
        maxgap=max((b-a for a,b in zip(s,s[1:])),default=0)
        # score numerators represent scores divided by 2*p; J=d/p.
        assert min(s)==min(strict) and max(s)==max(strict),(w,x,s,strict)
        assert maxgap<=d,(w,x,s,d,maxgap)
        report['admissible_weak_completions_checked']+=n
        report['all_missing']+=all(v is None for v in x)
        report['no_missing']+=all(v is not None for v in x)
        known=[v for v in x if v is not None];report['observed_ties']+=len(set(known))<len(known)
        report['nonzero_J']+=d>0
        report['strict_improvement_cases_at_new_boundary']+=d>0 # old condition requires numerator width >= 2*d
        report['half_bound_tight_cases']+=d>0 and maxgap==d
    return report
if __name__=='__main__': print(json.dumps(run(),indent=2))
