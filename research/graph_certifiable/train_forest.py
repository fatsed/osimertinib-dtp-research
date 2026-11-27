"""Matched forest-panel ERM, box training and exact DP cut generation.
Synthetic benchmark only; no target tuning or biological claims.
"""
import itertools as it
import json
import time
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix
from forest_oracle import features,minimize


def train(X,y,pairs,masks,mode,rho=.5,lam=.025):
    n,d=X.shape; p=len(pairs); s=p+1+2*n; size=s+p
    cost=np.r_[np.zeros(p+1),np.full(n,(1-rho)/n),np.full(n,rho/n),np.full(p,lam)]
    rows=[]; rhs=[]; Z=np.array([features(o,pairs) for o in X])
    def add(i,z,robust=True,unknown=None):
        a=np.zeros(size); a[:p]=-y[i]*z; a[p]=-y[i]; a[p+1+i+n*robust]=-1
        if unknown is not None: a[s:]=unknown
        rows.append(a); rhs.append(-1)
    for j in range(p):
        for sign in (-1,1):
            a=np.zeros(size); a[j]=sign; a[s+j]=-1; rows.append(a); rhs.append(0)
    obs=[[o[~np.isin(o,m)] for m in ms] for o,ms in zip(X,masks)]
    for i,z in enumerate(Z):
        add(i,z,False); add(i,z)
        if mode=='box':
            for m in masks[i]:
                u=np.isin(pairs,m).any(axis=1); add(i,z*~u,unknown=u)
    start=time.perf_counter()
    for step in range(100):
        sol=linprog(cost,A_ub=csr_matrix(np.array(rows)),b_ub=rhs,bounds=[(None,None)]*(p+1)+[(0,None)]*(2*n+p),method='highs')
        if not sol.success: raise RuntimeError(sol.message)
        w,b=sol.x[:p],sol.x[p]; added=0
        if mode in ('dp','enumerate'):
            for i,orders in enumerate(obs):
                best=(np.inf,None)
                for o in orders:
                    if mode=='dp': val,order=minimize(d,o,pairs,y[i]*w,y[i]*b)
                    else:
                        known=set(o)
                        val,order=min((float(y[i]*(features(a,pairs)@w+b)),a) for a in it.permutations(range(d)) if tuple(v for v in a if v in known)==tuple(o))
                    if val<best[0]: best=(val,order)
                if 1-best[0]-sol.x[p+1+n+i]>1e-7: add(i,features(best[1],pairs)); added+=1
        if not added: return w,b,dict(objective=float(sol.fun),rounds=step+1,seconds=time.perf_counter()-start,constraints=len(rows))
    raise RuntimeError('cut generation did not converge')


def evaluate(X,y,pairs,w,b,masks):
    acc=accepted=errors=checks=0; hinge=0.; by_class={str(k):[0,0,0] for k in (-1,1)}
    for o,t,ms in zip(X,y,masks):
        score=features(o,pairs)@w+b; acc+=t*score>1e-7
        for m in ms:
            seen=o[~np.isin(o,m)]; lo,_=minimize(len(o),seen,pairs,w,b); neg,_=minimize(len(o),seen,pairs,-w,-b); hi=-neg
            assert lo<=score+1e-7 and score<=hi+1e-7
            call=1 if lo>1e-7 else -1 if hi< -1e-7 else 0
            checks+=1; accepted+=bool(call); errors+=bool(call and call!=t); hinge+=max(0.,1-(lo if t==1 else -hi))
            rec=by_class[str(int(t))]; rec[0]+=1; rec[1]+=bool(call); rec[2]+=call==t
    return dict(accuracy=float(acc/len(y)),coverage=accepted/checks,selective_error=errors/accepted if accepted else None,correct_coverage=(accepted-errors)/checks,mean_mask_hinge=hinge/checks,n=len(y),checks=checks,class_counts=by_class)


def data(rng,n,d,shift):
    y=np.tile([-1.,1.],n//2);rng.shuffle(y)
    x=y[:,None]*np.linspace(-1,1,d)+rng.normal(0,shift,d)+rng.normal(0,1.1,(n,d))
    return np.argsort(x,axis=1),y


def tree_panel(X,y):
    d=X.shape[1]; edges=np.array(list(it.combinations(range(d),2)))
    z=np.array([features(o,edges) for o in X]); score=np.abs(z[y==1].mean(0)-z[y==-1].mean(0))
    parent=list(range(d)); chosen=[]
    def root(u):
        while parent[u]!=u: u=parent[u]
        return u
    for j in np.argsort(-score,kind='stable'):
        u,v=edges[j]; a,b=root(u),root(v)
        if a!=b: parent[a]=b; chosen.append((u,v))
    return np.array(chosen)


def main():
    result={'status':'synthetic_only','small_equivalence':[],'large':[]}
    for seed in (4201,4202,4203):
        rng=np.random.default_rng(seed); d=6
        X,y=data(rng,24,d,.4); pairs=tree_panel(X,y); masks=[[rng.choice(d,3,False)] for _ in y]
        _,_,a=train(X,y,pairs,masks,'enumerate'); _,_,b=train(X,y,pairs,masks,'dp')
        assert abs(a['objective']-b['objective'])<1e-7
        result['small_equivalence'].append(dict(seed=seed,enumerate=a,dp=b))
    for seed in (4211,4212,4213):
        rng=np.random.default_rng(seed);d=24
        trainsets=[data(rng,24,d,.5) for _ in range(3)]; testsets=[data(rng,40,d,.9) for _ in range(2)]
        X=np.vstack([a for a,b in trainsets]); y=np.concatenate([b for a,b in trainsets]); T=np.vstack([a for a,b in testsets]);t=np.concatenate([b for a,b in testsets]); pairs=tree_panel(X,y)
        masks=[[rng.choice(d,6,False) for _ in range(3)] for _ in y]; tm=[[rng.choice(d,6,False) for _ in range(8)] for _ in t]
        for mode in ('erm','box','dp'):
            w,b,fit=train(X,y,pairs,masks,mode,rho=0 if mode=='erm' else .5)
            result['large'].append(dict(seed=seed,mode=mode,fit=fit,test=evaluate(T,t,pairs,w,b,tm)))
    print(json.dumps(result,indent=2,default=lambda x:x.item()))

if __name__=='__main__': main()
