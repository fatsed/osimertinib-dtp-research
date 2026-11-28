"""Exploratory same-study, cross-replicate, lineage-disjoint day-3 prediction."""
import argparse,csv,gzip,hashlib,json
import numpy as np,pandas as pd
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import f_classif
from sklearn.metrics import roc_auc_score,balanced_accuracy_score,average_precision_score

def run(meta,matrix):
    m=pd.read_csv(meta,sep='\t'); assert m.index.is_unique
    z=m.dropna(subset=['lineage_barcode']); z=z[~z.lineage_barcode.str.contains(',',regex=False)]
    a=pd.crosstab(z.lineage_barcode,z.sample_name); groups=[]; lookup={}
    for rep in (1,2):
        x=a[[f'14_rep{rep}_{s}' for s in ('low','med','high')]].to_numpy(); n=x.sum(1)
        y=np.where(2*x[:,0]>n,1,np.where(2*x[:,2]>n,-1,0)); c=a[f'3_rep{rep}'].to_numpy()
        for i in np.flatnonzero((c>0)&(y!=0)):
            bar=a.index[i]; lookup[(rep,bar)]=len(groups); groups.append((rep,bar,int(y[i]),int(c[i])))
    with gzip.open(matrix,'rt') as f:
        header=next(csv.reader(f))[1:]; assert len(header)==len(set(header))==len(m) and set(header)==set(m.index)
        ids=[]; gs=[]
        for i,(name,bar) in enumerate(zip(m.loc[header,'sample_name'],m.loc[header,'lineage_barcode'])):
            if name in ('3_rep1','3_rep2') and isinstance(bar,str):
                g=lookup.get((int(name[-1]),bar))
                if g is not None: ids.append(i); gs.append(g)
        W=csr_matrix((np.ones(len(ids)),(gs,np.arange(len(ids)))),shape=(len(groups),len(ids)))
        ids=np.array(ids); genes=[]; counts=[]
        for line in f:
            gene,rest=line.split(',',1); v=np.fromstring(rest,sep=',',dtype=np.int64)
            if len(v)!=len(header) or np.any(v<0): raise ValueError('invalid counts or row length: '+gene)
            genes.append(gene); counts.append(W@v[ids])
    X=np.asarray(counts).T; total=X.sum(1); assert np.all(total>0)
    X=np.log1p(1e4*X/total[:,None]); rep,bar,y,c=map(np.array,zip(*groups)); fold=np.array([int(hashlib.sha256(s.encode()).hexdigest()[:8],16)%5 for s in bar])
    results=[]
    for train,test in ((1,2),(2,1)):
        preds={k:[] for k in ('size','expression','combined')}; truth=[]
        for k in range(5):
            tr=(rep==train)&(fold!=k); te=(rep==test)&(fold==k); assert not set(bar[tr])&set(bar[te])
            valid=np.flatnonzero((X[tr]>0).mean(0)>=.1); valid=valid[X[tr][:,valid].var(0)>1e-10]
            s=f_classif(X[tr][:,valid],y[tr])[0]; s=np.nan_to_num(s,nan=-np.inf); ix=valid[np.argsort(-s,kind='stable')[:100]]
            inputs={'size':np.log1p(c)[:,None],'expression':X[:,ix],'combined':np.column_stack((X[:,ix],np.log1p(c)))}
            truth.extend(y[te])
            for name,V in inputs.items():
                sc=StandardScaler().fit(V[tr]); model=LogisticRegression(C=.01,class_weight='balanced',max_iter=1000).fit(sc.transform(V[tr]),y[tr]); preds[name].extend(model.decision_function(sc.transform(V[te])))
        for name,p in preds.items():
            results.append(dict(train=train,test=test,method=name,n=len(truth),cycling=int(np.sum(np.array(truth)==1)),auc=roc_auc_score(truth,p),ap=average_precision_score(truth,p),ba=balanced_accuracy_score(truth,np.where(np.array(p)>0,1,-1))))
    return dict(status='exploratory_same_study_shared_founder_population_not_independent',genes=len(genes),cells=len(header),eligible_early_cells=len(ids),groups=len(groups),results=results)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('meta');p.add_argument('matrix');p.add_argument('out');a=p.parse_args();r=run(a.meta,a.matrix)
    with open(a.out,'x') as f: json.dump(r,f,indent=2)
    print(json.dumps(r,indent=2))
