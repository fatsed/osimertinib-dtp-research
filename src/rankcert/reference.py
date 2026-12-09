"""Exact completion extrema of an affine average-rank score (real arithmetic).
Missing values unrestricted; observed ties preserved. No retraining or imputation.
"""
import numpy as np

def lower(w,x):
    w=np.asarray(w,float); x=np.asarray(x,float)
    if w.ndim!=1 or x.shape!=w.shape or not np.isfinite(w).all() or np.isinf(x).any() or not len(w): raise ValueError('invalid input')
    known=np.isfinite(x); values=np.unique(x[known]); sizes=np.array([np.sum(x==v) for v in values],int); sums=np.array([w[x==v].sum() for v in values]); missing=np.sort(w[~known])[::-1]; k=len(missing)
    # state: i observed blocks, j missing singleton genes placed; raw ranks 1..p
    dp=np.r_[0.,np.cumsum(missing*np.arange(1,k+1))]; s=0
    for a,c in zip(sizes,sums):
        j=np.arange(k+1); nxt=dp+c*(s+j+(a+1)/2)
        s+=a
        for t in range(1,k+1): nxt[t]=min(nxt[t],nxt[t-1]+missing[t-1]*(s+t))
        dp=nxt
    return float(dp[k]/len(w))

def bounds(w,x,b=0.):
    if not np.isfinite(b): raise ValueError('invalid bias')
    return b+lower(w,x), b-lower(-np.asarray(w, dtype=float),x)

def box(w,x,b=0.):
    # Pairwise comparison relaxation, exact on complete observed data, including ties.
    w=np.asarray(w,float); x=np.asarray(x,float)
    if w.ndim!=1 or x.shape!=w.shape or not len(w) or not np.isfinite(w).all() or np.isinf(x).any() or not np.isfinite(b):
        raise ValueError('invalid input')
    n=len(w); c=b+w.sum()*(n+1)/(2*n); r=0.
    i,j=np.triu_indices(n,1); a=(w[i]-w[j])/(2*n); known=np.isfinite(x[i])&np.isfinite(x[j]); c+=np.dot(a[known],np.sign(x[i[known]]-x[j[known]]));r=np.abs(a[~known]).sum();return c-r,c+r
