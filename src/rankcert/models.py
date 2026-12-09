"""Historical source-only rank model recipes.

Two recipe variants are kept distinct to preserve operation order and historical
numerical evidence. The fixed three-line affine recipe is the one used by
rank-completion external_gate; the state-string helpers are used by base-study
and contribution audits. No held-out data should enter these fitting functions.
"""
import numpy as np
from scipy.stats import rankdata
from sklearn.feature_selection import f_classif
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

STATES = ("Control", "Acute", "DTP")

def fit_protected_rank(X,y,g):
    """Fit the archived three-training-line, 100-gene affine recipe."""
    r=rankdata(X,axis=1)/X.shape[1]; usable=np.flatnonzero(r.var(0)>1e-12); f=f_classif(r[:,usable],y==2)[0];good=np.isfinite(f)&(f>=0)
    ef=np.array([r[(g==l)&(y==2)][:,usable].mean(0)-r[(g==l)&(y==c)][:,usable].mean(0) for l in sorted(set(g)) for c in (0,1)])
    st=np.maximum(ef.min(0),(-ef).min(0)); score=np.where((st>0)&good,st*np.log1p(np.maximum(f,0)),-np.inf); ix=np.lexsort((usable,-score))[:100]; assert np.isfinite(score[ix]).all(); panel=usable[ix]
    ranks=rankdata(X[:,panel],axis=1)/100; sc=StandardScaler().fit(ranks);z=sc.transform(ranks);means=[z[y==c].mean(0) for c in (0,1,2)];V=np.stack([means[2]-means[0],means[2]-means[1]],1);U,s,_=np.linalg.svd(V,full_matrices=False);B=U[:,s>max(s[0]*1e-9,1e-12)]
    D=np.vstack([a-a.mean(0) for a in [np.stack([z[(g==l)&(y==c)].mean(0) for l in sorted(set(g))]) for c in (0,1,2)]])/3;D=D-(D@B)@B.T;ev,Q=np.linalg.eigh(D.T@D);P=(Q*(1/np.sqrt(1+np.maximum(ev,0))))@Q.T;P=(P+P.T)/2
    lr=LogisticRegression(C=.01,solver='liblinear',class_weight='balanced',max_iter=3000,random_state=42).fit(z@P,y==2); w=(P@lr.coef_[0])/sc.scale_;b=float(lr.intercept_[0]-w@sc.mean_);assert np.allclose(ranks@w+b,lr.decision_function(z@P));return panel,w,b,ranks.mean(0)

def panel(X,y,g,method):
    """Select the archived training-only base OLS or dual-contrast panel."""
    if method=='base_ols':
        # Base-inspired fixed-effect DTP-vs-Acute OLS t-statistic on log2TPM;
        # NOT limma/voom, not a reproduction of Criscione's biological endpoint.
        t=(y!='Control'); x=X[t]; yy=(y[t]=='DTP').astype(float); gg=g[t]
        design=np.column_stack([yy,*[(gg==a).astype(float) for a in sorted(set(gg))]])
        inv=np.linalg.inv(design.T@design); beta=inv@design.T@x
        resid=x-design@beta; var=(resid**2).sum(0)/(len(x)-design.shape[1]); score=np.abs(beta[0])/np.sqrt(np.maximum(var,1e-12)*inv[0,0])
        score[np.var(x,axis=0)<=1e-12]=-np.inf
    else:
        r=rankdata(X,axis=1)/X.shape[1]; usable=np.flatnonzero(r.var(0)>1e-12)
        f=f_classif(r[:,usable],y=='DTP')[0]
        effects=np.array([r[(g==l)&(y=='DTP')][:,usable].mean(0)-r[(g==l)&(y==c)][:,usable].mean(0) for l in sorted(set(g)) for c in ('Control','Acute')])
        st=np.maximum(effects.min(0),(-effects).min(0)); score=np.full(X.shape[1],-np.inf)
        score[usable]=np.where((st>0)&np.isfinite(f)&(f>=0),st*np.log1p(np.maximum(f,0)),-np.inf)
    ix=np.lexsort((np.arange(len(score)),-score))[:100]; assert np.isfinite(score[ix]).all()
    return ix

def root_inverse(K):
    """Return the archived inverse square-root shrinkage transform."""
    ev,Q=np.linalg.eigh(K); return (Q*(1/np.sqrt(1+np.maximum(ev,0))))@Q.T

def geometry(z,y,g):
    """Construct protected contrasts and the orthogonal deviation penalty."""
    lines=sorted(set(g)); means={c:z[y==c].mean(0) for c in STATES[:3]}
    V=np.stack([means['DTP']-means[c] for c in ('Control','Acute')],1)
    U,s,_=np.linalg.svd(V,full_matrices=False); B=U[:,s>max(s[0]*1e-9,1e-12)]; H=np.eye(z.shape[1])-B@B.T
    D=np.vstack([a-a.mean(0) for a in [np.stack([z[(g==l)&(y==c)].mean(0) for l in lines]) for c in STATES[:3]]])/len(lines)
    return B,H,(D@H).T@(D@H)
