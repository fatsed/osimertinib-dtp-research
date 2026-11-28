"""Exact empirical BA bounds under independent score completions and one shared cutoff.
Conditional on declared uncertainty sets; not a statistical confidence interval.
"""
import numpy as np

def cutoff_interval(ref, source):
    ref=np.asarray(ref,float); a,b=source
    if ref.ndim!=2 or ref.shape[1]!=2 or not len(ref) or not np.isfinite(ref).all() or np.any(ref[:,0]>ref[:,1]) or not np.isfinite([a,b]).all() or a>b: raise ValueError('invalid reference bounds')
    return float(max(ref[:,0]-b)),float(min(ref[:,1]-a))

def ba_bounds(y,intervals,cut):
    y=np.asarray(y,bool); z=np.asarray(intervals,float); a,b=map(float,cut)
    if z.shape!=(len(y),2) or not np.isfinite(z).all() or np.any(z[:,0]>z[:,1]) or not np.isfinite([a,b]).all() or a>b or not y.any() or y.all(): raise ValueError('invalid inputs')
    p=int(y.sum()); n=len(y)-p; l,u=z.T; den=2*p*n
    low=int((l[y]>a).sum())*n+int((u[~y]<=a).sum())*p
    high=int((u[y]>a).sum())*n+int((l[~y]<=a).sum())*p
    events={}
    for x,dl,dh in [(l[y],-n,0),(u[~y],p,0),(u[y],0,-n),(l[~y],0,p)]:
        for t in x:
            if a<t<=b:
                v=events.setdefault(float(t),[0,0]); v[0]+=dl;v[1]+=dh
    mi,ma=low,high
    for t,(dl,dh) in sorted(events.items()):
        low+=dl;high+=dh;mi=min(mi,low);ma=max(ma,high)
    independent=((int((l[y]>b).sum())*n+int((u[~y]<=a).sum())*p)/den,(int((u[y]>a).sum())*n+int((l[~y]<=b).sum())*p)/den)
    return (mi/den,ma/den),independent

def calls(intervals,cut,tol=1e-9):
    l,u=np.asarray(intervals).T;a,b=cut
    if a>b: raise ValueError('empty cutoff set')
    return np.where(l>b+tol,1,np.where(u<a-tol,-1,0))
