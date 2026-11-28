"""Retrospective train-only ATAC promoter support for an RNA classifier."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.feature_selection import f_classif
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score,roc_auc_score
import washout_gate as w

def read_atac(path,line):
    d=pd.read_csv(path,sep='\t',low_memory=False)
    cols=[f'{line}_{t}_{i}' for t in ('DMSO','osi_DTP') for i in range(1,4)]
    v=d[cols].to_numpy()
    assert d.id.is_unique and np.isfinite(v).all() and v.min()>=0 and np.all(v.sum(0)>0)
    promoter=d.annotation.str.startswith('Promoter',na=False)
    valid=promoter&d.SYMBOL.notna()&d.ENSEMBL.notna()
    assert (d.loc[valid].groupby('SYMBOL').ENSEMBL.nunique()<=1).all()
    agg=d.loc[valid].groupby('SYMBOL')[cols].sum()
    x=np.log2(1+agg.to_numpy()/v.sum(0)*1e6)
    return pd.Series(x[:,3:].mean(1)-x[:,:3].mean(1),index=agg.index)

def experiment(X,y,g,genes,names,atac):
    rows=[]; panels=[]; primary=np.isin(y,w.STATES[:3])
    for held in w.LINES:
        tr=(g!=held)&primary; te=(g==held)&primary
        lines=sorted(set(g[tr]))
        r=rankdata(X[tr],axis=1)/X.shape[1]; usable=np.flatnonzero(r.var(0)>1e-12)
        f=f_classif(r[:,usable],y[tr]=='DTP')[0]
        ef=np.array([r[(g[tr]==l)&(y[tr]=='DTP')][:,usable].mean(0)-r[(g[tr]==l)&(y[tr]==c)][:,usable].mean(0) for l in lines for c in ('Control','Acute')])
        st=np.maximum(ef.min(0),(-ef).min(0)); ok=(st>0)&np.isfinite(f)&(f>=0)
        cand=usable[ok]; base=st[ok]*np.log1p(np.maximum(f[ok],0))
        sign=np.where(ef[:,ok].min(0)>0,1,-1)
        A=np.array([atac[l].reindex(genes[cand]).to_numpy() for l in lines])
        observed=np.isfinite(A); n=observed.sum(0); A=np.nan_to_num(A,nan=0.)
        support=(np.tanh(A)*sign).mean(0); magnitude=np.abs(np.tanh(A)).mean(0)
        rng=np.random.default_rng(20261128)
        sham=support.copy()
        for k in range(4):
            ix=np.flatnonzero(n==k);sham[ix]=rng.permutation(support[ix])
        factors={'protected':np.zeros(len(cand)),'atac_signed':support,'atac_unsigned':magnitude,'atac_sham':sham}
        for method,aux in factors.items():
            p=cand[np.lexsort((cand,-base*2**aux))[:100]]
            if method=='protected': ref=p
            R=rankdata(X[:,p],axis=1)/len(p); sc=StandardScaler().fit(R[tr]); z=sc.transform(R); B,H,K=w.geometry(z[tr],y[tr],g[tr]); P=w.root_inverse(K)
            clf=LogisticRegression(C=.01,solver='liblinear',class_weight='balanced',max_iter=3000,random_state=42).fit(z[tr]@P,y[tr]=='DTP')
            scores=clf.decision_function(z[te]@P)
            for name,state,s in zip(names[te],y[te],scores):rows.append(dict(line=held,method=method,sample=name,state=state,score=float(s)))
            panels.append(dict(line=held,method=method,genes=genes[p].tolist(),overlap_baseline=int(len(set(p)&set(ref))),candidate_genes=len(cand),all_three_atac=int(sum(n==3)),mean_signed_support=float(np.mean(support[np.searchsorted(cand,p)]))))
    summary=[]
    for method in factors:
        a=[r for r in rows if r['method']==method]; t=np.array([r['state']=='DTP' for r in a]);s=np.array([r['score'] for r in a]); pred=s>0
        folds=[]
        for l in w.LINES:
            k=np.array([r['line']==l for r in a]);folds.append(dict(line=l,ba=float(balanced_accuracy_score(t[k],pred[k])),auc=float(roc_auc_score(t[k],s[k])),dtp_correct=int(sum(t[k]&pred[k])),acute_fp=int(sum(pred[k]&np.array([r['state']=='Acute' for r in a])[k]))))
        summary.append(dict(method=method,ba=float(balanced_accuracy_score(t,pred)),mean_auc=float(np.mean([a['auc'] for a in folds])),dtp_correct=int(sum(t&pred)),correct=int(sum(t==pred)),folds=folds))
    return dict(summary=summary,rows=rows,panels=panels)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--rna',type=Path,required=True);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--atac-dir',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    paths={l:a.atac_dir/f'GSE193256_{l}_ATAC_counts.filtered.annotated.tsv.gz' for l in w.LINES}
    atac={l:read_atac(path,l) for l,path in paths.items()}
    r=experiment(*w.read_inputs(a.rna,a.manifest),atac)
    r['status']='retrospective_same_study_no_independent_validation'
    r['input_hashes']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [*paths.values(),a.rna,a.manifest]}
    with a.out.open('x') as f:json.dump(r,f,indent=2)
    print(json.dumps(r['summary'],indent=2))
