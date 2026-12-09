"""Exploratory fixed-panel robust hinge learning; synthetic data only.
Exact separation enumerates strict-order completions, so use small panels.
No claim of methodological originality or biological validation.
"""
import itertools as it
import json
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix

N=7
PAIRS=np.array(list(it.combinations(range(N),2)))
P=len(PAIRS)
MASKS=list(it.combinations(range(N),2))


def pair_features(order):
    p=np.argsort(order)
    return np.where(p[PAIRS[:,0]]<p[PAIRS[:,1]],1.,-1.)


def completions(order, missing):
    missing=tuple(missing); unknown=set(missing)
    obs=[g for g in order if g not in unknown]
    rows=[]
    for slots in it.combinations(range(N),len(missing)):
        slots=set(slots)
        for perm in it.permutations(missing):
            a,b=iter(perm),iter(obs)
            rows.append(pair_features([next(a) if i in slots else next(b) for i in range(N)]))
    return np.unique(rows,axis=0)


def make_data(rng,n,domain):
    y=np.tile([-1.,1.],n//2)
    rng.shuffle(y)
    signal=np.array([-1.1,-.8,-.3,0,.3,.8,1.1])
    shift=rng.normal(0,domain,size=N)
    x=y[:,None]*signal+shift+rng.normal(0,1.1,size=(n,N))
    return np.argsort(x,axis=1),y


def train(orders,y,mode,masks,lam=.025,rho=1.):
    # Variables w, b, per-sample hinge xi, absolute weights t.
    n=len(y); d=P+1+2*n+P; start=P+1+2*n
    cost=np.r_[np.zeros(P+1),np.full(n,(1-rho)/n),np.full(n,rho/n),np.full(P,lam)]
    rows=[]; rhs=[]
    def row(i,z,unknown=None,robust=True):
        a=np.zeros(d); a[:P]=-y[i]*z; a[P]=-y[i]; a[P+1+i+n*robust]=-1
        if unknown is not None:a[start:]=unknown
        return a
    for j in range(P):
        for s in [-1,1]:
            a=np.zeros(d); a[j]=s; a[start+j]=-1; rows.append(a); rhs.append(0)
    alternatives=[]
    for i,o in enumerate(orders):
        z=pair_features(o); rows.append(row(i,z,robust=False)); rhs.append(-1)
        rows.append(row(i,z)); rhs.append(-1)
        if mode=='box':
            for m in masks[i]:
                u=np.isin(PAIRS,m).any(axis=1); rows.append(row(i,z*(~u),u)); rhs.append(-1)
        elif mode=='exact':
            alternatives.append(np.unique(np.vstack([completions(o,m) for m in masks[i]]),axis=0))
    for iteration in range(200):
        sol=linprog(cost,A_ub=csr_matrix(np.array(rows)),b_ub=rhs,bounds=[(None,None)]*(P+1)+[(0,None)]*(2*n+P),method='highs')
        if not sol.success:raise RuntimeError(sol.message)
        w,b=sol.x[:P],sol.x[P]
        added=0
        if mode=='exact':
            for i,A in enumerate(alternatives):
                j=np.argmin(y[i]*(A@w+b))
                if 1-y[i]*(A[j]@w+b)-sol.x[P+1+n+i]>1e-7:
                    rows.append(row(i,A[j]));rhs.append(-1);added+=1
        if not added:return w,b,dict(objective=float(sol.fun),rounds=iteration+1,constraints=len(rows))
    raise RuntimeError('separation did not converge')


def evaluate(orders,y,w,b):
    correct=[]; accepted=[]; errors=[]; box_accepted=[]; worst=[]
    for o,label in zip(orders,y):
        z=pair_features(o); f=z@w+b; correct.append(label*f>0)
        for m in MASKS:
            A=completions(o,m); scores=A@w+b; lo,hi=scores.min(),scores.max()
            u=np.isin(PAIRS,m).any(axis=1); center=z[~u]@w[~u]+b; rad=np.abs(w[u]).sum()
            assert center-rad<=lo+1e-7 and hi<=center+rad+1e-7
            assert lo<=f+1e-7 and f<=hi+1e-7
            pred=1 if lo>1e-7 else -1 if hi< -1e-7 else 0
            if pred: assert pred*f>0
            accepted.append(pred!=0); errors.append(pred!=0 and pred!=label)
            box_accepted.append(center-rad>1e-7 or center+rad< -1e-7)
            worst.append(max(0,1-min(label*scores)))
    return dict(full_accuracy=float(np.mean(correct)),exact_coverage=float(np.mean(accepted)),box_coverage=float(np.mean(box_accepted)),selective_error=float(sum(errors)/sum(accepted)) if any(accepted) else None,worst_mask_hinge=float(np.mean(worst)),n_samples=len(y),mask_checks=len(accepted))


def main():
    # Three predetermined seeds. Same data, masks, graph and regularizer for all methods.
    results=[]
    for seed in (577,809,1619):
        rng=np.random.default_rng(seed)
        trainsets=[make_data(rng,24,.5) for _ in range(3)]
        testsets=[make_data(rng,40,.9) for _ in range(2)]
        X=np.vstack([a for a,b in trainsets]); y=np.concatenate([b for a,b in trainsets])
        T=np.vstack([a for a,b in testsets]); t=np.concatenate([b for a,b in testsets])
        masks=[[MASKS[j] for j in rng.choice(len(MASKS),size=4,replace=False)] for _ in y]
        for mode,rho in [('erm',0.),('box',.25),('exact',.25),('box',.5),('exact',.5),('box',.75),('exact',.75)]:
            w,b,fit=train(X,y,mode,masks,rho=rho)
            results.append(dict(seed=seed,method=mode+'_'+str(rho),fit=fit,test=evaluate(T,t,w,b)))
    summary={m:{k:float(np.mean([r['test'][k] for r in results if r['method']==m])) for k in ('full_accuracy','exact_coverage','box_coverage','worst_mask_hinge')} for m in sorted(set(r['method'] for r in results))}
    print(json.dumps(dict(status='synthetic_only',results=results,mean=summary),indent=2))

if __name__=='__main__':main()
