"""Independent classical chain-decomposition comparator and reference-gap condition.
Exact mathematical claims are in real arithmetic; this is floating-point code.
"""
import numpy as np

def chain_lower(w,x):
    w=np.asarray(w,float); x=np.asarray(x,float)
    if w.ndim!=1 or x.shape!=w.shape or not len(w) or not np.isfinite(w).all() or np.isinf(x).any():
        raise ValueError('invalid input')
    n=len(w)
    known=np.isfinite(x); o=np.flatnonzero(known);o=o[np.argsort(x[o],kind='stable')];v=x[o]
    starts=np.r_[0,np.flatnonzero(np.diff(v))+1] if len(o) else np.array([],int)
    a=np.diff(np.r_[starts,len(o)]);c=np.add.reduceat(w[o],starts) if len(o) else np.array([])
    stack=[]
    for i,(l,s) in enumerate(zip(a,c)):
        stack.append((i,i+1,int(l),float(s)))
        while len(stack)>1 and stack[-2][3]*stack[-1][2]<stack[-1][3]*stack[-2][2]:
            j,k,u,v0=stack.pop();h,_,p,q=stack.pop();stack.append((h,k,p+u,q+v0))
    missing=np.sort(w[~known])[::-1];j=0;t=0;val=0.
    for h,k,p,q in stack:
        while j<len(missing) and missing[j]*p>=q:
            t+=1;val+=t*missing[j];j+=1
        for i in range(h,k):
            val+=c[i]*(t+(a[i]+1)/2);t+=a[i]
    while j<len(missing):
        t+=1;val+=t*missing[j];j+=1
    return val/n

def chain_bounds(w,x,b=0.):
    if not np.isfinite(b): raise ValueError('invalid bias')
    w=np.asarray(w,float);return b+chain_lower(w,x),b-chain_lower(-w,x)

def gap_bound(w,x):
    w=np.asarray(w,float);x=np.asarray(x,float)
    if w.ndim!=1 or x.shape!=w.shape or not len(w) or not np.isfinite(w).all() or np.isinf(x).any():
        raise ValueError('invalid input')
    k=np.isfinite(x);m=w[~k];p=len(x)
    if not len(m):return 0.
    v=np.unique(x[k]);a=np.array([(x==z).sum() for z in v]);c=np.array([w[x==z].sum() for z in v]);d=float(np.ptp(m))
    if len(v):d=max(d,float(np.max(np.abs(a[:,None]*np.array([m.min(),m.max()])[None,:]-c[:,None]))))
    return d/p
