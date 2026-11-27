import argparse,hashlib,itertools,json,time
import numpy as np,pandas as pd
from scipy.stats import rankdata
from sklearn.feature_selection import f_classif
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from rank_certificate import bounds,box

def verify():
    rng=np.random.default_rng(90210)
    for _ in range(120):
        n=6;w=rng.integers(-4,5,n);x=rng.integers(0,3,n).astype(float);x[rng.choice(n,2,False)]=np.nan
        # all strict placements and ties with observed values; enough grid points for two missing
        grid=sorted(set(np.arange(-1,4,.25))|set(x[np.isfinite(x)])); ix=np.flatnonzero(np.isnan(x)); vals=[]
        for a in itertools.product(grid,repeat=2):
            v=x.copy();v[ix]=a;vals.append(w@rankdata(v)/n)
        assert np.allclose(bounds(w,x),[min(vals),max(vals)])
    return 120

def fit(X,y,g):
    r=rankdata(X,axis=1)/X.shape[1]; usable=np.flatnonzero(r.var(0)>1e-12); f=f_classif(r[:,usable],y==2)[0];good=np.isfinite(f)&(f>=0)
    ef=np.array([r[(g==l)&(y==2)][:,usable].mean(0)-r[(g==l)&(y==c)][:,usable].mean(0) for l in sorted(set(g)) for c in (0,1)])
    st=np.maximum(ef.min(0),(-ef).min(0)); score=np.where((st>0)&good,st*np.log1p(np.maximum(f,0)),-np.inf); ix=np.lexsort((usable,-score))[:100]; assert np.isfinite(score[ix]).all(); panel=usable[ix]
    ranks=rankdata(X[:,panel],axis=1)/100; sc=StandardScaler().fit(ranks);z=sc.transform(ranks);means=[z[y==c].mean(0) for c in (0,1,2)];V=np.stack([means[2]-means[0],means[2]-means[1]],1);U,s,_=np.linalg.svd(V,full_matrices=False);B=U[:,s>max(s[0]*1e-9,1e-12)]
    D=np.vstack([a-a.mean(0) for a in [np.stack([z[(g==l)&(y==c)].mean(0) for l in sorted(set(g))]) for c in (0,1,2)]])/3;D=D-(D@B)@B.T;ev,Q=np.linalg.eigh(D.T@D);P=(Q*(1/np.sqrt(1+np.maximum(ev,0))))@Q.T;P=(P+P.T)/2
    lr=LogisticRegression(C=.01,solver='liblinear',class_weight='balanced',max_iter=3000,random_state=42).fit(z@P,y==2); w=(P@lr.coef_[0])/sc.scale_;b=float(lr.intercept_[0]-w@sc.mean_);assert np.allclose(ranks@w+b,lr.decision_function(z@P));return panel,w,b,ranks.mean(0)

def run(path):
    d=pd.read_csv(path,sep='\t'); assert d.shape==(19712,61) and d.gene.is_unique and np.isfinite(d.iloc[:,1:].to_numpy()).all(); g=[];y=[];cols=[]
    for line in ('H1975','HCC2935','HCC827','PC9'):
        for c,tag in enumerate(('DMSO','osi_acute','osi_DTP')):
            for j in range(1,4):cols.append(f'{line}_{tag}_{j}');g.append(line);y.append(c)
    X=d[cols].to_numpy().T;g=np.array(g);y=np.array(y);rng=np.random.default_rng(20261128); rows=[];clean=[];timing=[0.,0.]
    for line in sorted(set(g)):
        tr=g!=line;te=~tr;p,w,b,mean=fit(X[tr],y[tr],g[tr]);
        for x,state,name in zip(X[te][:,p],y[te],np.array(cols)[te]):
            f=float(rankdata(x)@w/100+b); label=1 if state==2 else -1; clean.append(dict(line=line,sample=name,state=int(state),score=f,correct=bool(f*label>0)))
            for k in (7,10,20,30):
                for rep in range(20):
                    m=rng.choice(100,k,False); v=x.copy();v[m]=np.nan; t=time.perf_counter();lo,hi=bounds(w,v,b);timing[0]+=time.perf_counter()-t;t=time.perf_counter();bl,bh=box(w,v,b);timing[1]+=time.perf_counter()-t;assert bl<=lo+1e-9<=hi+2e-9 and hi<=bh+1e-9 and lo<=f+1e-9 and f<=hi+1e-9
                    known=np.isfinite(v);ri=mean.copy();ri[known]=rankdata(v[known])/known.sum();imp=float(ri@w+b); call=lambda l,h:1 if l>1e-9 else -1 if h< -1e-9 else 0
                    rows.append(dict(line=line,sample=name,state=int(state),k=k,rep=rep,exact=call(lo,hi),box=call(bl,bh),imp=1 if imp>0 else -1,label=label,lo=lo,hi=hi,bl=bl,bh=bh,complete=f))
    summary=[]
    for k in (7,10,20,30):
        a=[r for r in rows if r['k']==k];s={'k':k,'n':len(a),'exact_width':float(np.mean([r['hi']-r['lo'] for r in a])),'box_width':float(np.mean([r['bh']-r['bl'] for r in a]))}
        for m in ('exact','box','imp'):
            accepted=[r for r in a if r[m]];s[m]={'coverage':len(accepted)/len(a),'error':sum(r[m]!=r['label'] for r in accepted)/len(accepted) if accepted else None,'dtp_correct_coverage':sum(r[m]==1 and r['label']==1 for r in a)/sum(r['label']==1 for r in a),'flips':sum(r[m]!=(1 if r['complete']>0 else -1) for r in accepted)}
        summary.append(s)
    return {'status':'retrospective_reconstructed_recipe_not_frozen_replay','sha256':hashlib.sha256(open(path,'rb').read()).hexdigest(),'verification_cases':verify(),'clean':clean,'summary':summary,'timing_seconds':timing,'predictions':rows}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('input');p.add_argument('output');a=p.parse_args();r=run(a.input);json.dump(r,open(a.output,'x'),indent=2);print(json.dumps({k:v for k,v in r.items() if k!='predictions'},indent=2))
