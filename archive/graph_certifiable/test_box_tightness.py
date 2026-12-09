"""Check a structural sufficient/necessary condition, in strict-order model.
No biological data. Zero weights ignored exactly for integer tests.
"""
import itertools as it
import json
import numpy as np
from forest_oracle import features,minimize


def mixed_vertices(pairs,w,tol=0.):
    incoming=set(); outgoing=set()
    for (u,v),a in zip(pairs,w):
        if abs(a)<=tol: continue
        if a>0: u,v=v,u
        outgoing.add(int(u)); incoming.add(int(v))
    return incoming&outgoing


def box(obs,pairs,w):
    pos={u:i for i,u in enumerate(obs)}; c=r=0.
    for (u,v),a in zip(pairs,w):
        if u in pos and v in pos: c+=a if pos[u]<pos[v] else -a
        else: r+=abs(a)
    return c-r,c+r


def check():
    rng=np.random.default_rng(4220); counts={'no_mixed':0,'mixed':0,'oracle_checks':0}
    n=5; allpairs=np.array(list(it.combinations(range(n),2))); perms=list(it.permutations(range(n)))
    for i in range(100):
        if i%2:
            part=rng.integers(0,2,n); pairs=allpairs[part[allpairs[:,0]]!=part[allpairs[:,1]]]
            w=np.where(part[pairs[:,0]]==0,-1.,1.)*rng.integers(1,5,len(pairs))
        else:
            pairs=allpairs[rng.random(len(allpairs))<.55]; w=rng.choice([-3.,-1.,1.,3.],len(pairs))
        mixed=mixed_vertices(pairs,w); scores=np.array([features(o,pairs)@w for o in perms]); tight=True
        for k in (1,2):
            for missing in it.combinations(range(n),k):
                known=set(range(n))-set(missing); groups={}
                for j,p in enumerate(perms): groups.setdefault(tuple(v for v in p if v in known),[]).append(j)
                for obs,idx in groups.items():
                    low,high=scores[idx].min(),scores[idx].max(); a,b=box(obs,pairs,w)
                    assert a<=low<=high<=b
                    val,witness=minimize(n,obs,pairs,w)
                    assert val==low and tuple(v for v in witness if v in known)==obs
                    counts['oracle_checks']+=1
                    tight &= (a==low and b==high)
        assert tight == (not mixed)
        counts['mixed' if mixed else 'no_mixed']+=1
    print(json.dumps(counts,indent=2))

if __name__=='__main__': check()
