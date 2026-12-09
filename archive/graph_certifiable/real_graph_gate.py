"""Retrospective source LOCO feasibility gate; no independent validation.
Run beside forest_oracle.py and train_forest.py in the existing research branch.
"""
import argparse
import importlib.util
import itertools
import json
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from forest_oracle import features, minimize, box_witness
from train_forest import train

PANEL=24
RHO=.5
LAM=.025
MISSING=6
SEED=20261128


def select_graph(X,y,g,genes,kind):
    # Training-only marginal rank effects; gene panel shared by both graphs.
    r=rankdata(X,axis=1,method='average')/X.shape[1]
    effects=np.array([r[(g==l)&(y==2)].mean(0)-r[(g==l)&(y==c)].mean(0)
                      for l in sorted(set(g)) for c in (0,1)])
    score=np.abs(effects.mean(0)); order=np.lexsort((np.asarray(genes),-score))[:PANEL]
    # Fixed gene-id tie policy: index follows lexical order, not target data.
    order=order[np.argsort(np.asarray(genes)[order])]
    ranks=np.argsort(X[:,order],axis=1,kind='stable')
    pairs=np.array(list(itertools.combinations(range(PANEL),2)))
    Z=np.array([features(o,pairs) for o in ranks])
    e=np.array([Z[(g==l)&(y==2)].mean(0)-Z[(g==l)&(y==c)].mean(0)
                for l in sorted(set(g)) for c in (0,1)])
    direction=np.sign(e.mean(0)); strength=np.abs(e.mean(0))
    if kind=='stable':
        strength=np.maximum(0,np.min(e*direction,axis=0))
    parent=list(range(PANEL)); incoming=set(); outgoing=set(); chosen=[]; remaining=set(range(len(pairs)))
    def root(a):
        while parent[a]!=a: a=parent[a]
        return a
    while len(chosen)<PANEL-1:
        candidates=[]
        for j in remaining:
            u,v=map(int,pairs[j]); a,b=root(u),root(v)
            if a==b: continue
            if direction[j]>0: u,v=v,u
            bonus=(int(u in incoming and u not in outgoing)+int(v in outgoing and v not in incoming)) if kind=='stable' and strength[j]>0 else 0
            candidates.append((-(strength[j]*(1+.25*bonus)),-strength[j],j))
        _,_,j=min(candidates); remaining.remove(j); a,b=map(int,pairs[j]); parent[root(a)]=root(b)
        u,v=(b,a) if direction[j]>0 else (a,b)
        if strength[j]>0: outgoing.add(u); incoming.add(v)
        chosen.append(j)
    return order,pairs[chosen]


def benchmark(genes,ids,X,y,g):
    X=np.asarray(X,float); y=np.asarray(y); g=np.asarray(g); genes=np.asarray(genes); ids=np.asarray(ids)
    if X.shape!=(len(y),len(genes)) or len(ids)!=len(y) or len(set(ids))!=len(ids) or len(set(genes))!=len(genes) or not np.isfinite(X).all(): raise ValueError('invalid matrix')
    if len(set(g))!=4 or any(sum((g==l)&(y==c))!=3 for l in set(g) for c in (0,1,2)) or len(y)!=36: raise ValueError('expected 4 lines x 3 states x 3 samples')
    if len(genes)<PANEL: raise ValueError('too few genes')
    results=[]; predictions=[]
    for fold,line in enumerate(sorted(set(g))):
        tr=g!=line; te=~tr; rng=np.random.default_rng(SEED+fold)
        train_masks=[[rng.choice(PANEL,MISSING,replace=False) for _ in range(3)] for _ in y[tr]]
        test_masks=[[rng.choice(PANEL,MISSING,replace=False) for _ in range(12)] for _ in y[te]]
        # Balanced binary hinge: repeat positive rows and identical masks once.
        idx=np.r_[np.arange(tr.sum()),np.flatnonzero(y[tr]==2)]
        label=np.where(y[tr][idx]==2,1.,-1.)
        for graph in ('mean','stable'):
            panel,pairs=select_graph(X[tr],y[tr],g[tr],genes,graph)
            A=np.argsort(X[tr][:,panel],axis=1,kind='stable'); B=np.argsort(X[te][:,panel],axis=1,kind='stable')
            for mode in ('erm','box','dp'):
                w,b,fit=train(A[idx],label,pairs,[train_masks[i] for i in idx],mode,rho=0 if mode=='erm' else RHO,lam=LAM)
                scores=np.array([features(o,pairs)@w+b for o in B]); truth=y[te]==2
                # Same certificate evaluator for all models; record box exactness and class-wise calls.
                rows=[]; tight=0; incoming=set(); outgoing=set()
                for (u,v),a in zip(pairs,w):
                    if a==0: continue
                    if a>0:u,v=v,u
                    outgoing.add(int(u)); incoming.add(int(v))
                for sid,order,state,score,ms in zip(ids[te],B,y[te],scores,test_masks):
                    for j,m in enumerate(ms):
                        obs=order[~np.isin(order,m)]; lo,_=minimize(PANEL,obs,pairs,w,b); neg,_=minimize(PANEL,obs,pairs,-w,-b); hi=-neg
                        assert lo<=score+1e-7 and hi>=score-1e-7
                        tight+=int(box_witness(PANEL,obs,pairs,w,b) is not None and box_witness(PANEL,obs,pairs,-w,-b) is not None)
                        call=1 if lo>1e-7 else -1 if hi< -1e-7 else 0
                        if call: assert call*score>0
                        rows.append(dict(gsm=str(sid),state=int(state),mask=j,missing_genes=genes[panel[m]].tolist(),lower=float(lo),upper=float(hi),call=call,correct=bool(call==(1 if state==2 else -1)),score=float(score)))
                accepted=[r for r in rows if r['call']]; correct=sum(r['correct'] for r in accepted)
                result=dict(line=str(line),graph=graph,mode=mode,fit=fit,ba=float(balanced_accuracy_score(truth,scores>0)),auc=float(roc_auc_score(truth,scores)),coverage=len(accepted)/len(rows),selective_error=1-correct/len(accepted) if accepted else None,correct_coverage=correct/len(rows),box_exact=tight/len(rows),mixed_vertices=len(incoming&outgoing),panel=genes[panel].tolist(),edges=pairs.tolist(),weights=w.tolist(),bias=float(b),state_counts={str(c):{'n':sum(r['state']==c for r in rows),'accepted':sum(r['state']==c for r in accepted),'correct':sum(r['state']==c and r['correct'] for r in accepted)} for c in (0,1,2)})
                results.append(result); predictions.extend(dict(line=str(line),graph=graph,mode=mode,**r) for r in rows)
    return dict(status='retrospective_development_only',settings=dict(panel=PANEL,missing=MISSING,rho=RHO,lam=LAM,seed=SEED),folds=results,predictions=predictions)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--run',action='store_true'); p.add_argument('--self-test',action='store_true'); p.add_argument('--output',type=Path); a=p.parse_args()
    if a.self_test:
        rng=np.random.default_rng(29); y=np.tile(np.repeat(np.arange(3),3),4); g=np.repeat(list('ABCD'),9); X=rng.normal(size=(36,40))+y[:,None]*np.linspace(-1,1,40); genes=[f'G{i:03}' for i in range(40)]; ids=[str(i) for i in range(36)]
        r=benchmark(genes,ids,X,y,g); assert len(r['folds'])==24 and len(r['predictions'])==2592; print('Synthetic smoke test passed: 24 folds/models, 2592 mask predictions. No biological performance claim.'); return
    if not a.run or a.output is None: p.error('use --self-test or --run --output NEW.json')
    if a.output.exists(): raise FileExistsError(a.output)
    path=Path(__file__).resolve().parents[2]/'scripts/21_group_consistent_rank_selection.py'
    spec=importlib.util.spec_from_file_location('stage21_gate',path); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    genes,ids,X,y,g,provenance=mod.load_data(); r=benchmark(genes,ids,X,y,g); r['provenance']=provenance
    with a.output.open('x',encoding='utf-8') as f: json.dump(r,f,indent=2,default=lambda x:x.item() if hasattr(x,'item') else str(x))

if __name__=='__main__': main()
