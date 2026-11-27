"""Matched hybrid oracle versus pure DP, same training and masks."""
import json
import time
import numpy as np
import train_forest as t
from forest_oracle import minimize,hybrid_minimize
from test_box_tightness import box


def main():
    rng=np.random.default_rng(4230); check=0; stats={}
    for _ in range(300):
        n=10; X,y=t.data(rng,16,n,.5); pairs=t.tree_panel(X,y); w=rng.integers(-5,6,len(pairs)); obs=rng.permutation(n)[:5]
        for sign in (-1,1):
            a,_=minimize(n,obs,pairs,sign*w); b,order=hybrid_minimize(n,obs,pairs,sign*w,stats=stats)
            assert a==b and tuple(v for v in order if v in set(obs))==tuple(obs)
            if b==box(obs,pairs,sign*w)[0]: assert b==a
            check+=1
    result={'oracle_checks':check,'oracle_stats':stats,'training':[]}
    for seed in (4211,4212,4213):
        rng=np.random.default_rng(seed);d=24
        a=[t.data(rng,24,d,.5) for _ in range(3)]; c=[t.data(rng,40,d,.9) for _ in range(2)]
        X=np.vstack([x for x,y in a]); y=np.concatenate([y for x,y in a]); T=np.vstack([x for x,y in c]); z=np.concatenate([y for x,y in c]);pairs=t.tree_panel(X,y)
        masks=[[rng.choice(d,6,False) for _ in range(3)] for _ in y]; tm=[[rng.choice(d,6,False) for _ in range(8)] for _ in z]
        stats={}
        t.minimize=minimize; _,_,ref=t.train(X,y,pairs,masks,'dp')
        t.minimize=lambda *a,**kw: hybrid_minimize(*a,**kw,stats=stats)
        w,b,fit=t.train(X,y,pairs,masks,'dp'); assert abs(ref['objective']-fit['objective'])<1e-7
        t.minimize=minimize; test=t.evaluate(T,z,pairs,w,b,tm)
        result['training'].append(dict(seed=seed,dp=ref,hybrid=fit,stats=stats,test=test))
    print(json.dumps(result,indent=2,default=lambda x:x.item()))

if __name__=='__main__': main()
