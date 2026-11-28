"""Exploratory, locked RNA-only gate; no causal or independent-validation claim."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.feature_selection import f_classif
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

LINES=('H1975','HCC2935','HCC827','PC9')
PRIMARY=('DMSO','osi_acute','osi_DTP')
# Use an explicit 60-row manifest with columns gene_matrix_column,cell_line,state.
STATES=('Control','Acute','DTP','ShortWashout','LongWashout')
METHODS=('base_ols','dual_plain','protected','washout_protected','sham_protected')

def read_inputs(path,manifest):
    d=pd.read_csv(path,sep='\t'); m=pd.read_csv(manifest,dtype=str)
    assert d.shape==(19712,61) and d.gene.is_unique and d.gene.notna().all()
    assert set(m.columns)=={'gene_matrix_column','cell_line','state'}
    assert len(m)==60 and m.gene_matrix_column.is_unique and set(m.gene_matrix_column)==set(d.columns[1:])
    assert set(m.cell_line)==set(LINES) and set(m.state)==set(STATES)
    assert len(m.groupby(['cell_line','state']))==20 and (m.groupby(['cell_line','state']).size()==3).all()
    for line in LINES:
        for state,tag in zip(STATES[:3],PRIMARY):
            assert set(m.loc[(m.cell_line==line)&(m.state==state),'gene_matrix_column'])=={f'{line}_{tag}_{i}' for i in range(1,4)}
    X=d[m.gene_matrix_column].to_numpy(float).T
    assert np.isfinite(X).all()
    return X,m.state.to_numpy(),m.cell_line.to_numpy(),d.gene.to_numpy(),m.gene_matrix_column.to_numpy()

def panel(X,y,g,method):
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
    ev,Q=np.linalg.eigh(K); return (Q*(1/np.sqrt(1+np.maximum(ev,0))))@Q.T

def geometry(z,y,g):
    lines=sorted(set(g)); means={c:z[y==c].mean(0) for c in STATES[:3]}
    V=np.stack([means['DTP']-means[c] for c in ('Control','Acute')],1)
    U,s,_=np.linalg.svd(V,full_matrices=False); B=U[:,s>max(s[0]*1e-9,1e-12)]; H=np.eye(z.shape[1])-B@B.T
    D=np.vstack([a-a.mean(0) for a in [np.stack([z[(g==l)&(y==c)].mean(0) for l in lines]) for c in STATES[:3]]])/len(lines)
    return B,H,(D@H).T@(D@H)

def auxiliary(z,y,g,H):
    # Only source ShortWashout (all 24h), not heterogeneous LongWashout.
    W=np.stack([z[(g==l)&(y=='ShortWashout')].mean(0)-z[(g==l)&(y=='DTP')].mean(0) for l in sorted(set(g))])@H
    return W.T@W/len(W)

def sham(K,B,seed=20261128):
    # Same rank and spectrum as washout penalty, random directions within protected complement.
    ev,Q=np.linalg.eigh(K); vals=ev[ev>max(ev[-1]*1e-10,1e-12)]
    if not len(vals): return np.zeros_like(K)
    H=np.eye(len(K))-B@B.T; Z=H@np.random.default_rng(seed).normal(size=(len(K),len(vals)))
    U,_=np.linalg.qr(Z); return (U*vals)@U.T

def run(X,y,g,genes,names):
    rows=[]; diagnostics=[]
    for held in LINES:
        tr=g!=held; pri=np.isin(y,STATES[:3]); train=tr&pri
        for method in METHODS:
            p=panel(X[train],y[train],g[train],method)
            R=X[:,p] if method=='base_ols' else rankdata(X[:,p],axis=1)/len(p)
            sc=StandardScaler().fit(R[train]); z=sc.transform(R); B,H,K=geometry(z[train],y[train],g[train])
            W=auxiliary(z[tr],y[tr],g[tr],H); S=sham(W,B)
            if method in ('base_ols','dual_plain'): P=np.eye(len(p))
            else: P=root_inverse(K+(W if method=='washout_protected' else S if method=='sham_protected' else 0))
            assert np.allclose(P@B,B,atol=1e-8)
            clf=LogisticRegression(C=.01,solver='liblinear',class_weight='balanced',max_iter=3000,random_state=42).fit(z[train]@P,y[train]=='DTP')
            test=~tr; scores=clf.decision_function(z[test]@P)
            for name,state,score in zip(names[test],y[test],scores): rows.append(dict(line=held,method=method,sample=name,state=state,score=float(score)))
            diagnostics.append(dict(line=held,method=method,protected_rank=int(B.shape[1]),washout_penalty_trace=float(np.trace(W)),sham_trace=float(np.trace(S)),panel=genes[p].tolist()))
    summary=[]
    for method in METHODS:
        a=[r for r in rows if r['method']==method and r['state'] in STATES[:3]]; y0=np.array([r['state']=='DTP' for r in a]); scores=np.array([r['score'] for r in a]); pred=scores>0
        per=[]
        for line in LINES:
            k=np.array([r['line']==line for r in a]); per.append(dict(line=line,ba=float(balanced_accuracy_score(y0[k],pred[k])),auc=float(roc_auc_score(y0[k],scores[k])),dtp_recall=float(pred[k&y0].mean())))
        summary.append(dict(method=method,pooled_ba=float(balanced_accuracy_score(y0,pred)),macro_line_auc=float(np.mean([r['auc'] for r in per])),dtp_correct=int((pred&y0).sum()),folds=per))
    return dict(status='retrospective_source_only_not_independent',summary=summary,rows=rows,diagnostics=diagnostics)

def verify():
    # Algebraic tests only: not a data experiment.
    rng=np.random.default_rng(42)
    for _ in range(100):
        p=20; B,_=np.linalg.qr(rng.normal(size=(p,2))); H=np.eye(p)-B@B.T
        D=rng.normal(size=(5,p))@H; W=D.T@D; S=sham(W,B)
        assert np.allclose(np.linalg.eigvalsh(W),np.linalg.eigvalsh(S),atol=1e-8)
        for K in (W,S,W+S):
            P=root_inverse(K); assert np.allclose(P@B,B,atol=1e-8)
            assert np.linalg.eigvalsh(P).min()>0
            assert np.linalg.eigvalsh(P).max()<=1+1e-8
    print('100 algebraic cases passed; no biological performance tested')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--self-test',action='store_true');p.add_argument('--rna',type=Path);p.add_argument('--manifest',type=Path);p.add_argument('--out',type=Path);a=p.parse_args()
    if a.self_test: verify()
    else:
        if not all((a.rna,a.manifest,a.out)): p.error('provide RNA, manifest and output')
        r=run(*read_inputs(a.rna,a.manifest));r['hashes']={str(x.name):hashlib.sha256(x.read_bytes()).hexdigest() for x in (a.rna,a.manifest)}
        with a.out.open('x') as f: json.dump(r,f,indent=2,allow_nan=False)
        print(json.dumps(r['summary'],indent=2))
