"""Retrospective GSE255958 transfer; fixed PC9-excluded source recipe.
No target data used to fit, calibrate, or select a model. Exact real-arithmetic
completion bounds only; no measurement-shift or biological accuracy guarantee.
"""
import argparse, hashlib, json, re, tarfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from evaluate import fit
from rank_certificate import bounds, box

IDS=[f'GSM{i}' for i in range(8083374,8083383)]

def digest(p):
    with open(p,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def freeze(source):
    d=pd.read_csv(source,sep='\t'); assert d.shape==(19712,61) and d.gene.is_unique and d.gene.notna().all() and np.isfinite(d.iloc[:,1:].to_numpy()).all()
    cols=[]; y=[]; g=[]
    for l in ('H1975','HCC2935','HCC827'):
        for c,tag in enumerate(('DMSO','osi_acute','osi_DTP')):
            for j in range(1,4): cols.append(f'{l}_{tag}_{j}'); y.append(c); g.append(l)
    p,w,b,mean=fit(d[cols].to_numpy().T,np.array(y),np.array(g))
    return dict(status='source_only_reconstructed_recipe_not_historical_frozen_replay',source_sha256=digest(source),training_columns=cols,genes=d.gene.iloc[p].tolist(),weights=w.tolist(),bias=b,mean_ranks=mean.tolist(),threshold=0.)

def read_target(path):
    out={}
    with tarfile.open(path,'r:*') as tf:
        for member in tf:
            name=Path(member.name).name; matches=re.findall(r'GSM\d+',name)
            if not member.isfile() or not name.endswith('.genes.results.gz') or len(matches)!=1 or matches[0] not in IDS: continue
            gsm=matches[0]
            if gsm in out or member.size>50_000_000: raise ValueError('duplicate or excessive member')
            with tf.extractfile(member) as stream: d=pd.read_csv(stream,compression='gzip',sep='\t',dtype={'gene_id':str},keep_default_na=False)
            raw=d.gene_id.str.strip(); values=pd.to_numeric(d.TPM,errors='raise').to_numpy(float)
            if raw.duplicated().any() or (raw=='').any() or not np.isfinite(values).all() or (values<0).any(): raise ValueError('invalid RSEM identifiers or TPM')
            ids=raw.map(lambda x: re.fullmatch(r'(.+)_\1',x).group(1) if re.fullmatch(r'(.+)_\1',x) else x)
            keep=~ids.duplicated(keep=False); data=dict(zip(ids[keep],values[keep])); assert len(data)>=15000
            out[gsm]=data
    if set(out)!=set(IDS): raise ValueError('missing target samples: '+str(set(IDS)-set(out)))
    return out

def score(model,target):
    w=np.array(model['weights']); mean=np.array(model['mean_ranks']); b=model['bias']; genes=model['genes']; rows=[]
    for j,gsm in enumerate(IDS):
        x=np.array([target[gsm].get(g,np.nan) for g in genes]); known=np.isfinite(x)
        if known.sum()<90: raise ValueError(f'{gsm}: fewer than 90 matched genes')
        lo,hi=bounds(w,x,b); bl,bh=box(w,x,b); assert bl<=lo+1e-8 and hi<=bh+1e-8
        v=mean.copy(); v[known]=rankdata(x[known])/known.sum(); s=float(w@v+b)
        call=lambda l,h: 1 if l>1e-9 else -1 if h< -1e-9 else 0
        rows.append(dict(gsm=gsm,state=('Control','Acute','DTP')[j//3],label=1 if j>=6 else -1,missing=[g for g,k in zip(genes,known) if not k],lower=lo,upper=hi,box_lower=bl,box_upper=bh,imputed_score=s,imputed=1 if s>0 else -1,exact=call(lo,hi),box=call(bl,bh)))
    summary={}
    for method in ('imputed','box','exact'):
        accepted=[r for r in rows if r[method]!=0]
        summary[method]=dict(accepted=len(accepted),correct=sum(r[method]==r['label'] for r in accepted),wrong=sum(r[method]!=r['label'] for r in accepted),abstained=9-len(accepted),dtp_positive=sum(r[method]==1 for r in rows[6:]),dtp_negative=sum(r[method]==-1 for r in rows[6:]),dtp_abstained=sum(r[method]==0 for r in rows[6:]))
    summary['imputed']['ba']=float(balanced_accuracy_score([r['label'] for r in rows],[r['imputed'] for r in rows])); summary['imputed']['auc']=float(roc_auc_score([r['label'] for r in rows],[r['imputed_score'] for r in rows]))
    return dict(status='retrospective_target_previously_inspected',summary=summary,rows=rows)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('source',type=Path);p.add_argument('output',type=Path);p.add_argument('--target',type=Path); a=p.parse_args()
    model=freeze(a.source); result={'model':model}
    if a.target: result['target']=score(model,read_target(a.target));result['target_sha256']=digest(a.target)
    with a.output.open('x') as f:json.dump(result,f,indent=2)
    print('Saved',a.output)
