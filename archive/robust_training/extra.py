"""Matched comparator and external audit; previously inspected target."""
import argparse,json,sys,hashlib
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score,roc_auc_score
import gate as q
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'research'/'rank_completion'))
from fast_rank_certificate import bounds
from external_gate import read_target,IDS
from alias_transfer_audit import ALIASES
def run(rna,manifest,target):
    X,y,g,genes,names=q.inputs(rna,manifest);out=[];external=[]
    rng=np.random.default_rng(710);maxerr=0.
    for i in range(500):
        n=int(rng.integers(3,101));x=rng.integers(0,10,n).astype(float);w=rng.normal(size=n) if i%2 else rng.integers(-4,5,n).astype(float);m=rng.choice(n,int(rng.integers(0,n+1)),False);v=x.copy();v[m]=np.nan;o=q.Oracle(x,m);a=o.argmin(w)@w;b=o.argmin(-w)@w;L,U=bounds(w,v);maxerr=max(maxerr,abs(a-L),abs(b-U));assert np.allclose([a,b],[L,U],atol=1e-9)
    for held in q.base.LINES:
        tr=g!=held;te=~tr;panel=q.base.panel(X[tr],y[tr],g[tr],'protected');R=rankdata(X[:,panel],axis=1)/100;sc=StandardScaler().fit(R[tr]);Z=sc.transform(R);B,H,K=q.base.geometry(Z[tr],y[tr],g[tr]);P=q.base.root_inverse(K);lr=LogisticRegression(C=.01,solver='liblinear',class_weight='balanced',max_iter=3000,random_state=42).fit(Z[tr]@P,y[tr]=='DTP');w=(P@lr.coef_[0])/sc.scale_;bias=float(lr.intercept_[0]-w@sc.mean_)
        rr=q.refs(g[tr],y[tr],names[tr]);rt=R[tr]@w;train_y=y[tr];train_g=g[tr];relative=[];labels=[]
        for l,ref in rr.items():
            ev=np.setdiff1d(np.flatnonzero(train_g==l),ref);relative.extend(rt[ev]-rt[ref].mean());labels.extend(train_y[ev]=='DTP')
        a=np.array(relative);b=np.array(labels);unique=np.unique(a);ts=np.r_[unique[0]-1,(unique[:-1]+unique[1:])/2,unique[-1]+1];t=float(ts[np.argmax([balanced_accuracy_score(b,a>v) for v in ts])])
        r=q.evaluate(X[te][:,panel],y[te],g[te],names[te],w,t);ref=q.refs(g[te],y[te],names[te])[held];ev=np.setdiff1d(np.arange(sum(te)),ref);clean=R[te][ev]@w+bias;truth=y[te][ev]=='DTP'
        out.append(dict(held=held,mode='protected_anchored',**r));out.append(dict(held=held,mode='protected_fixed',ba=float(balanced_accuracy_score(truth,clean>0)),auc=float(roc_auc_score(truth,clean)),dtp=int(sum((clean>0)&truth))))
        if held!='PC9':continue
        D=read_target(target);pg=genes[panel];V=np.array([[D[i].get(a,D[i].get(ALIASES.get(a,''),np.nan)) for a in pg] for i in IDS]);assert np.isfinite(V).all();Y=np.repeat(['Control','Acute','DTP'],3);G=np.repeat('PC9',9);N=np.array(IDS)
        external=[dict(mode='protected_anchored',**q.evaluate(V,Y,G,N,w,t))];clean=rankdata(V,axis=1)[2:]@w/100+bias;truth=Y[2:]=='DTP';external.append(dict(mode='protected_fixed',ba=float(balanced_accuracy_score(truth,clean>0)),auc=float(roc_auc_score(truth,clean)),dtp=int(sum((clean>0)&truth))))
        for mode in ('clean','augment','robust'):
            W,T,diag=q.fit(X[tr][:,panel],y[tr],g[tr],names[tr],mode);external.append(dict(mode=mode,diag=diag,**q.evaluate(V,Y,G,N,W,T)))
    return dict(oracle_checks=500,max_error=maxerr,source_comparators=out,external=external,hashes={x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in (rna,target,manifest)})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('rna',type=Path);p.add_argument('manifest',type=Path);p.add_argument('target',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
    with a.out.open('x') as f:json.dump(run(a.rna,a.manifest,a.target),f,indent=2)
