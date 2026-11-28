import itertools
import json
import time
import numpy as np
from scipy.stats import rankdata
from completion_transfer_audit import audit
from fast_rank_certificate import bounds

# Independent recurrence transcribed from repository rank_certificate.py.
def dp_lower(w,x):
    known=np.isfinite(x); values=np.unique(x[known]); sizes=[np.sum(x==v) for v in values]; sums=[w[x==v].sum() for v in values]; missing=np.sort(w[~known])[::-1]; k=len(missing)
    dp=np.r_[0.,np.cumsum(missing*np.arange(1,k+1))]; s=0
    for a,c in zip(sizes,sums):
        nxt=dp+c*(s+np.arange(k+1)+(a+1)/2);s+=a
        for t in range(1,k+1): nxt[t]=min(nxt[t],nxt[t-1]+missing[t-1]*(s+t))
        dp=nxt
    return float(dp[k]/len(w))

def main():
    rng=np.random.default_rng(20261128); maxerr=0.; timings={}
    for n, trials in [(6,500),(25,400),(100,300),(500,30)]:
        cases=[]
        for _ in range(trials):
            w=rng.normal(size=n);x=rng.integers(0,max(2,n//3),size=n).astype(float);x[rng.choice(n,int(rng.integers(0,n+1)),replace=False)]=np.nan;cases.append((w,x))
        t=time.perf_counter(); old=[(dp_lower(w,x),-dp_lower(-w,x)) for w,x in cases];td=time.perf_counter()-t
        t=time.perf_counter(); new=[bounds(w,x) for w,x in cases];tf=time.perf_counter()-t
        err=float(np.max(np.abs(np.array(old)-new)));maxerr=max(maxerr,err);assert np.allclose(old,new,rtol=1e-10,atol=1e-10)
        timings[str(n)]={'cases':trials,'dp_seconds':td,'hull_seconds':tf,'max_abs_error':err}
    # exhaustive completion grid includes all relative placements and ties for two missing genes.
    for _ in range(80):
        n=6;w=rng.integers(-5,6,n);x=rng.integers(0,3,n).astype(float);ix=rng.choice(n,2,False);x[ix]=np.nan; scores=[]
        for pair in itertools.product(np.arange(-1,4,.25),repeat=2):
            a=x.copy();a[ix]=pair;scores.append(w@rankdata(a)/n)
        assert np.allclose(bounds(w,x),(min(scores),max(scores)))
    # Exhaustively test cohort extrema over finite independent score sets.
    for _ in range(250):
        y=[1,1,-1,-1]; sets=[sorted(set(rng.integers(-3,4,3))) for _ in y];t=int(rng.integers(-3,4));r=audit([(v,min(s),max(s)) for v,s in zip(y,sets)],t)
        auc=[];ba=[]
        for p in itertools.product(*sets):
            auc.append(sum(float(p[i]>p[j])+.5*float(p[i]==p[j]) for i in (0,1) for j in (2,3))/4)
            ba.append(sum((a>t)==(b==1) for a,b in zip(p,y))/4)
        assert r['auc_bounds']==[min(auc),max(auc)] and r['ba_bounds']==[min(ba),max(ba)]
    print(json.dumps({'status':'algorithmic_checks_only_not_biological_validation','dp_comparisons':1230,'exhaustive_rank_cases':80,'exhaustive_metric_cases':250,'max_abs_error':maxerr,'timings':timings},indent=2))

if __name__=='__main__':main()
