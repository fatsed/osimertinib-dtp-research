"""Replay comparison on real source and reference-gap checks on saved shared-shift result."""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/p) for p in ('base_study','rank_completion')]
import washout_gate as w
from rank_certificate import bounds as dp,box
from fast_rank_certificate import bounds
from classical_and_gap import chain_bounds,gap_bound
def run(rna,manifest,shared):
    rng=np.random.default_rng(20261128);err=0
    for n in [6,25,100,500]:
        for i in range(200):
            z=rng.integers(-4,5,n).astype(float) if i%2 else rng.normal(size=n);x=rng.integers(0,max(2,n//3),n).astype(float);x[rng.choice(n,int(rng.integers(0,n+1)),False)]=np.nan
            a=np.array(bounds(z,x));b=np.array(chain_bounds(z,x));assert np.allclose(a,b,atol=1e-10);err=max(err,float(abs(a-b).max()))
    X,y,g,genes,names=w.read_inputs(rna,manifest);primary=np.isin(y,w.STATES[:3]);cases=[];labels=[];clean=[];groups=[];checks=[]
    rng=np.random.default_rng(20261128)
    for line in sorted(set(g)):
        tr=(g!=line)&primary;te=(g==line)&primary;p=w.panel(X[tr],y[tr],g[tr],'protected');R=rankdata(X[:,p],axis=1)/len(p);sc=StandardScaler().fit(R[tr]);Z=sc.transform(R);B,H,K=w.geometry(Z[tr],y[tr],g[tr]);P=w.root_inverse(K);lr=LogisticRegression(C=.01,solver='liblinear',class_weight='balanced',max_iter=3000,random_state=42).fit(Z[tr]@P,y[tr]=='DTP');ww=(P@lr.coef_[0])/sc.scale_;bias=float(lr.intercept_[0]-ww@sc.mean_)
        for x,yy in zip(X[te][:,p],y[te]):
            for k in (7,10,20,30):
                for rep in range(20):
                    z=x.copy();z[rng.choice(100,k,False)]=np.nan;cases.append((ww,z,bias));labels.append(yy=='DTP');clean.append(float(rankdata(x)@ww/100+bias));groups.append(k)
        score=R@ww+bias;W=float(np.ptp(score[tr&(y=='Control')]));ref=np.flatnonzero(te&(y=='Control'));ref=ref[np.argsort(names[ref])][:2]
        for r in shared['rows']:
            if r['line']!=line:continue
            z=X[ref][:,p].copy();z[:,r['mask']]=np.nan;d=max(gap_bound(ww,a) for a in z);checks.append(dict(line=line,k=r['k'],rep=r['rep'],envelope_width=W,max_gap_bound=d,passes=bool(W>=d)))
    results={};timings={}
    for name,f in [('dp',dp),('hull',bounds),('chain',chain_bounds),('box',box)]:
        ts=[]
        for _ in range(3):
            t=time.perf_counter();z=np.array([f(*c) for c in cases]);ts.append(time.perf_counter()-t)
        results[name]=z;timings[name]=ts
    exact=results['hull'];assert np.allclose(results['dp'],exact,atol=1e-10) and np.allclose(results['chain'],exact,atol=1e-10)
    assert np.all(exact[:,0]<=np.array(clean)+1e-9) and np.all(exact[:,1]>=np.array(clean)-1e-9)
    rows=[];labels=np.array(labels);groups=np.array(groups)
    for k in (7,10,20,30):
        for name in results:
            z=results[name][groups==k];y0=labels[groups==k];call=np.where(z[:,0]>1e-9,1,np.where(z[:,1]<-1e-9,-1,0));rows.append(dict(k=k,method=name,n=len(z),accepted=int(sum(call!=0)),wrong=int(sum((call!=0)&(call!=np.where(y0,1,-1)))),dtp_correct=int(sum((call==1)&y0)),mean_width=float(np.mean(z[:,1]-z[:,0]))))
    return dict(synthetic_cases=800,synthetic_max_abs_error=err,real_cases=len(cases),real_max_abs_error={n:float(abs(z-exact).max()) for n,z in results.items() if n!='box'},timings=timings,summary=rows,reference_checks=checks)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('rna',type=Path);p.add_argument('manifest',type=Path);p.add_argument('shared',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
    with a.out.open('x') as f:json.dump(run(a.rna,a.manifest,json.loads(a.shared.read_text())),f,indent=2)
