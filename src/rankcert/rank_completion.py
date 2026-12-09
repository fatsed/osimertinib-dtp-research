"""Classical chain scheduling specialization; not novel scheduling theory.
Exact in real arithmetic. Floating-point outputs are not formal machine proofs.
The original DP is preserved as a reference. Missing expression: NaN only.
"""
import numpy as np


def lower(w, x):
    w=np.asarray(w,float); x=np.asarray(x,float)
    if w.ndim!=1 or x.shape!=w.shape or not len(w) or not np.isfinite(w).all() or np.isinf(x).any():
        raise ValueError('invalid input')
    known=np.isfinite(x); n=len(w)
    order=np.argsort(x[known],kind='stable'); v=x[known][order]; z=w[known][order]
    # Observed tie blocks, in increasing expression order.
    starts=np.flatnonzero(np.r_[True,v[1:]!=v[:-1]]) if len(v) else np.array([],dtype=int)
    sizes=np.diff(np.r_[starts,len(v)]) if len(v) else np.array([],dtype=int)
    sums=np.add.reduceat(z,starts) if len(v) else np.array([])
    # In an observed-only sequence, each block has mean rank s+(a+1)/2.
    base=float(np.dot(sums,np.cumsum(sizes)-(sizes-1)/2))
    missing=np.sort(w[~known])[::-1]
    base+=float(np.dot(missing,np.arange(1,len(missing)+1)))
    base+=float(len(missing)*sums.sum())  # all missing before observed blocks initially
    # Putting missing weight t after an observed prefix changes objective by
    # prefix_length*t - prefix_weight. Select the minimizing prefix for each t.
    # Lower hull of (prefix_length, -prefix_weight), slopes nondecreasing.
    hull=[(0,0.)]; a=0; c=0.
    for size,total in zip(sizes,sums):
        a+=int(size); c-=float(total)
        while len(hull)>=2:
            x0,y0=hull[-2];x1,y1=hull[-1]
            if (y1-y0)*(a-x1)<(c-y1)*(x1-x0): break
            hull.pop()
        hull.append((a,c))
    # As t decreases, a minimizing prefix moves only right; feasible interleaving.
    j=0
    for t in missing:
        while j+1<len(hull) and (hull[j+1][0]-hull[j][0])*t+hull[j+1][1]-hull[j][1]<=0:
            j+=1
        a,c=hull[j]; base+=a*t+c
    return float(base/n)


def bounds(w,x,b=0.):
    if not np.isfinite(b): raise ValueError('invalid bias')
    return b+lower(w,x),b-lower(-np.asarray(w, dtype=float),x)
