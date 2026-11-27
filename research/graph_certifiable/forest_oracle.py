"""Strict-order forest separation oracle with a minimizing witness.
Experimental finite-precision solver, not a formal numerical certificate.
"""
import numpy as np
from collections import deque


def features(order, pairs):
    p = np.argsort(order)
    return np.where(p[pairs[:, 0]] < p[pairs[:, 1]], 1., -1.)


def minimize(n, observed, pairs, weights, bias=0.):
    observed=list(observed); pairs=np.asarray(pairs,dtype=int).reshape(-1,2); weights=np.asarray(weights,float)
    if (len(set(observed))!=len(observed) or not set(observed)<=set(range(n))
        or weights.shape!=(len(pairs),) or not np.isfinite(weights).all() or not np.isfinite(bias)
        or np.any(pairs<0) or np.any(pairs>=n) or np.any(pairs[:,0]==pairs[:,1])
        or len({tuple(sorted(e)) for e in pairs})!=len(pairs)):
        raise ValueError('invalid graph or observed order')
    m=len(observed); pos={u:i for i,u in enumerate(observed)}; missing=set(range(n))-set(observed)
    adj={u:[] for u in missing}; delta={u:np.zeros(m+1) for u in missing}; fixed=float(bias)
    for (u,v),w in zip(pairs,weights):
        if u in pos and v in pos: fixed+=w if pos[u]<pos[v] else -w
        elif u in pos: delta[v][0]-=w; delta[v][pos[u]+1]+=2*w
        elif v in pos: delta[u][0]+=w; delta[u][pos[v]+1]-=2*w
        else: adj[u].append((v,w)); adj[v].append((u,-w))
    seen=set(); gaps={}; groups=[[] for _ in range(m+1)]; arcs=[]
    for root in sorted(missing):
        if root in seen: continue
        parent={root:None}; todo=[root]; seen.add(root)
        for u in todo:
            for v,w in adj[u]:
                if v==parent[u]: continue
                if v in seen: raise ValueError('missing-induced graph is cyclic')
                seen.add(v); parent[v]=u; todo.append(v)
        dp={u:np.cumsum(delta[u]) for u in todo}; choices={}; a=np.arange(m+1)
        for u in reversed(todo):
            for v,w in adj[u]:
                if parent.get(v)!=u: continue
                d=dp[v]; pre=a.copy(); suf=a.copy()
                for i in range(1,m+1):
                    if d[pre[i-1]]<=d[i]: pre[i]=pre[i-1]
                for i in range(m-1,-1,-1):
                    if d[suf[i+1]]<=d[i]: suf[i]=suf[i+1]
                cost=np.vstack((np.r_[np.inf,d[pre[:-1]]]-w,d-abs(w),np.r_[d[suf[1:]],np.inf]+w))
                pick=cost.argmin(0); choices[v]=np.choose(pick,[np.r_[0,pre[:-1]],a,np.r_[suf[1:],m]])
                dp[u]+=cost[pick,a]
        gaps[root]=int(dp[root].argmin()); fixed+=dp[root][gaps[root]]
        for u in todo:
            groups[gaps[u]].append(u)
            for v,w in adj[u]:
                if parent.get(v)!=u: continue
                gaps[v]=int(choices[v][gaps[u]])
                if gaps[v]==gaps[u]: arcs.append((u,v) if w<=0 else (v,u))
    out=[]; children={u:[] for u in missing}; degree={u:0 for u in missing}
    for u,v in arcs: children[u].append(v); degree[v]+=1
    for i,group in enumerate(groups):
        q=deque(u for u in group if degree[u]==0); count=0
        while q:
            u=q.popleft(); out.append(u); count+=1
            for v in children[u]:
                degree[v]-=1
                if not degree[v]: q.append(v)
        if count!=len(group): raise AssertionError('invalid witness')
        if i<m: out.append(observed[i])
    value=float(features(out,pairs)@weights+bias)
    if not np.isclose(value,fixed,atol=1e-8,rtol=1e-10): raise AssertionError('witness mismatch')
    return value,np.asarray(out)


def box_witness(n,observed,pairs,weights,bias=0.):
    """Return exact minimum and witness if the independent bound is attainable.
    Otherwise return None. Inputs must satisfy minimize's graph contract.
    The union of observed chain and minimizing unknown-edge arcs must be a DAG.
    """
    pos={u:i for i,u in enumerate(observed)}; children=[[] for _ in range(n)]; degree=[0]*n
    def arc(u,v): children[u].append(v); degree[v]+=1
    for u,v in zip(observed,observed[1:]): arc(u,v)
    for (u,v),w in zip(pairs,weights):
        if (u in pos and v in pos) or w==0: continue
        if w>0: u,v=v,u
        arc(u,v)
    q=deque(u for u in range(n) if degree[u]==0); out=[]
    while q:
        u=q.popleft(); out.append(u)
        for v in children[u]:
            degree[v]-=1
            if degree[v]==0: q.append(v)
    if len(out)!=n: return None
    return float(features(out,pairs)@weights+bias),np.asarray(out)


def hybrid_minimize(n,observed,pairs,weights,bias=0.,stats=None):
    """Fast exact certificate first, then forest DP on infeasible box cases."""
    result=box_witness(n,observed,pairs,weights,bias)
    if stats is not None:
        key='box' if result is not None else 'dp'; stats[key]=stats.get(key,0)+1
    return result if result is not None else minimize(n,observed,pairs,weights,bias)
