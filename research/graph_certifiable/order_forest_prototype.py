"""Exact score extrema for a fixed observed strict order and a forest of missing vertices.
Synthetic verification only. No biological dataset or trained classifier is used.
Edge (u,v,w) contributes w if u precedes v, -w otherwise.
"""
import itertools
import time
import numpy as np

def forest_min(n, obs, edges, bias=0):
    obs=list(obs); m=len(obs); pos={v:i for i,v in enumerate(obs)}
    missing=[v for v in range(n) if v not in pos]
    delta={v:np.zeros(m+1) for v in missing}
    base={v:0.0 for v in missing}
    adj={v:[] for v in missing}; fixed=float(bias)
    for u,v,w in edges:
        if not w: continue
        if u in pos and v in pos:
            fixed += w if pos[u]<pos[v] else -w
        elif u in pos:
            base[v]-=w; delta[v][pos[u]+1]+=2*w
        elif v in pos:
            base[u]+=w; delta[u][pos[v]+1]-=2*w
        else:
            adj[u].append((v,w)); adj[v].append((u,-w))
    seen=set()
    for root in missing:
        if root in seen: continue
        parent={root:None}; order=[root]; seen.add(root)
        for u in order:
            for v,w in adj[u]:
                if v==parent[u]: continue
                if v in seen: raise ValueError('Missing-induced graph is cyclic')
                seen.add(v); parent[v]=u; order.append(v)
        dp={u:base[u]+np.cumsum(delta[u]) for u in order}
        for u in reversed(order):
            for v,w in adj[u]:
                if parent.get(v)!=u: continue
                d=dp[v]
                # u precedes v if gap(u)<gap(v); ties can choose either in a forest.
                lo=np.r_[np.inf,np.minimum.accumulate(d)[:-1]]-w
                hi=np.r_[np.minimum.accumulate(d[::-1])[::-1][1:],np.inf]+w
                dp[u]+=np.minimum(np.minimum(lo,hi),d-abs(w))
        fixed+=float(dp[root].min())
    return fixed

def bounds(n,obs,edges,bias=0):
    return forest_min(n,obs,edges,bias), -forest_min(n,obs,[(u,v,-w) for u,v,w in edges],-bias)

def brute(n,obs,edges,bias=0):
    known=set(obs); scores=[]
    for p in itertools.permutations(range(n)):
        if tuple(v for v in p if v in known)!=tuple(obs): continue
        pos={v:i for i,v in enumerate(p)}
        scores.append(bias+sum(w if pos[u]<pos[v] else -w for u,v,w in edges))
    return min(scores),max(scores)

def box(obs,edges,bias=0):
    pos={v:i for i,v in enumerate(obs)}; c=bias; r=0
    for u,v,w in edges:
        if u in pos and v in pos: c+=w if pos[u]<pos[v] else -w
        else: r+=abs(w)
    return c-r,c+r

def make(rng,m,k):
    n=m+k; perm=rng.permutation(n).tolist(); obs=perm[:m]; missing=perm[m:]; edges=[]
    for i in range(1,k):
        if rng.random()<.8: edges.append((missing[i],missing[int(rng.integers(i))],int(rng.choice([-5,-3,-1,1,3,5]))))
    for i,u in enumerate(obs):
        for v in obs[i+1:]+missing:
            if rng.random()<.4: edges.append((u,v,int(rng.choice([-5,-3,-1,1,3,5]))))
    return n,obs,edges,int(rng.integers(-10,11))

def cert(lu): return lu[0]>0 or lu[1]<0

def main():
    rng=np.random.default_rng(20261128); tighter=cb=ce=0
    for i in range(300):
        m=i%8; k=7-m
        n,obs,e,b=make(rng,m,k); a=bounds(n,obs,e,b); ref=brute(n,obs,e,b); q=box(obs,e,b)
        assert a==ref,(a,ref); assert q[0]<=a[0]<=a[1]<=q[1]
        tighter+=a!=q; cb+=cert(q); ce+=cert(a)
    print('300/300 exact; tighter',tighter,'certified box',cb,'forest',ce)
    try: bounds(3,[],[(0,1,1),(1,2,1),(2,0,1)])
    except ValueError: print('cycle correctly rejected')
    else: raise AssertionError('cycle accepted')
    for m,k in [(50,50),(100,100),(200,200),(500,500)]:
        n,obs,e,b=make(rng,m,k)
        ts=[]
        for _ in range(5):
            start=time.perf_counter(); a=bounds(n,obs,e,b); ts.append(time.perf_counter()-start)
        print(f'm={m} k={k} edges={len(e)} median_ms={np.median(ts)*1000:.2f} bounds={a}')
if __name__=='__main__':main()
