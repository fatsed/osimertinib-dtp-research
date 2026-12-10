"""Frozen MILE controlled masks: exact integer arithmetic on represented weights."""
import argparse,csv,gzip,json,math,time,tracemalloc
from collections import Counter
from fractions import Fraction as Q
from pathlib import Path
import numpy as np
from mile_affine import (inputs,matrix,sha,require,normalized,labels,rational,exact_score,
                         metrics,call,write_json,write_csv,independent)
MODEL_SHA='334fe826c9ed07500764d3c776b366f47d32a2997f9bb474060f81cc28df7992'
SEED=20261128
KS=(7,10,20,30)
FAMILIES=('random','weight','low_expression','high_expression')
NAMES=('logistic','linear_svm','nearest_centroid')
def load(a):
    require(sha(a.models)==MODEL_SHA,'original frozen model bytes changed')
    models=[m for m in json.loads(a.models.read_text())['models'] if m['universe']=='common']
    require(tuple(m['model'] for m in models)==NAMES,'unexpected model order')
    mappings,roles=inputs(a.mapping); by={int(r['entrez']):r for r in mappings['common']}
    panel=models[0]['panel']; require(all(m['panel']==panel for m in models),'panel mismatch')
    probes=[by[p['entrez']]['source_probe'] for p in panel]
    require(probes==[p['source_probe'] for p in panel],'probe mismatch')
    require(all(by[p['entrez']]['target_probe']==p['source_probe'] for p in panel),'target probe mismatch')
    return models,roles,probes
def mask_plan(a):
    models,roles,probes=load(a);rs=[r for r in roles if r['role']=='source_train']
    data,qc=matrix(a.matrix,'source',set(probes),rs)
    require(qc['nonfinite']==0,'nonfinite training panel')
    X=np.column_stack([data[p] for p in probes]); mean=normalized(X).mean(0)
    rows=[]
    for mi,m in enumerate(models):
        w=np.abs(m['weights']); w=w/(w.mean() or 1)
        # Common random/expression masks across models; weight masks model-specific.
        for fi,f in enumerate(FAMILIES):
            weights={'random':np.ones(100),'weight':w+0.01,'low_expression':(1-mean)**4+0.01,'high_expression':mean**4+0.01}[f]
            for k in KS:
                for rep in range(30):
                    rng=np.random.default_rng(np.random.SeedSequence([SEED,fi,k,rep,mi if f=='weight' else 0]))
                    mask=sorted(rng.choice(100,k,replace=False,p=weights/weights.sum()).tolist())
                    rows.append(dict(model=m['model'],family=f,k=k,rep=rep,mask=mask))
    a.out.mkdir(parents=True,exist_ok=False)
    write_json(a.out/'masks.json',dict(models_sha256=MODEL_SHA,source_qc=qc,rows=rows))
    print(json.dumps(dict(status='source_only_mask_plan',rows=len(rows),mask_sha256=sha(a.out/'masks.json'),source_qc=qc)))
def lower2(blocks,missing):
    stack=[]
    for i,(a,c) in enumerate(blocks):
        stack.append((i,i+1,a,c))
        while len(stack)>1:
            h,_,p,q=stack[-2];j,k,u,v=stack[-1]
            if q*u>=v*p:break
            stack[-2:]=[(h,k,p+u,q+v)]
    pos=j=val=0
    for h,k,p,q in stack:
        while j<len(missing) and missing[j]*p>=q:
            pos+=1;val+=2*pos*missing[j];j+=1
        for a,c in blocks[h:k]:
            val+=c*(2*pos+a+1);pos+=a
    for t in missing[j:]:
        pos+=1;val+=2*pos*t
    return val
def blocks_for(groups,known,w):
    blocks=[]
    for g in groups:
        a=c=0
        for j in g:
            if known[j]:a+=1;c+=w[j]
        if a:blocks.append((a,c))
    return blocks
def scaled(w,b):
    f=list(map(Q,w))+[Q(b)];D=math.lcm(*(x.denominator for x in f))
    ints=[int(x*D) for x in f]
    return ints[:-1],ints[-1]*2*len(w),2*len(w)*D
def groups_for(x):
    order=np.argsort(x,kind='stable');groups=[]
    for i in order.tolist():
        if groups and x[i]==x[groups[-1][0]]:groups[-1].append(i)
        else:groups.append([i])
    return groups
def box_radius(w,known):
    return sum(abs(w[i]-w[j]) for i in range(len(w)) for j in range(i+1,len(w)) if not known[i] or not known[j])
def evaluate_one(blocks,miss,negmiss,bias,base,rad):
    lo=bias+lower2(blocks,miss);hi=bias-lower2([(a,-c) for a,c in blocks],negmiss)
    pos=0;center=base;nk=sum(a for a,c in blocks)
    for a,c in blocks:
        center+=c*(2*pos+a-nk);pos+=a
    return (lo,hi),(center-rad,center+rad)
def gap(blocks,miss):
    return max([miss[0]-miss[-1]]+[abs(a*t-c) for a,c in blocks for t in (miss[0],miss[-1])]) if miss else 0
def ba_bounds(y,z,cut):
    p=sum(y);n=len(y)-p;lo=hi=p*n;events={}
    for t,(l,u) in zip(y,z):
        for v,dl,dh in ((l,-n,0),(u,0,-n)) if t else ((u,p,0),(l,0,p)):
            a,b=events.get(v,(0,0));events[v]=(a+dl,b+dh)
    mn=mx=None
    for v,(dl,dh) in sorted(events.items()):
        if v>cut[1]:break
        if v>cut[0] and mn is None:mn,mx=lo,hi
        lo+=dl;hi+=dh
        if v>cut[0]:mn,mx=min(mn,lo),max(mx,hi)
    if mn is None:mn,mx=lo,hi
    return Q(mn,2*p*n),Q(mx,2*p*n)
def stat(y,z,bx,clean,den):
    d=[call(v) for v in z];bc=[call(v) for v in bx]
    require(all(c==0 or (c==1)==(v>0) for c,v in zip(d,clean)),'full score flip')
    require(all(c==0 or c==d0 for c,d0 in zip(bc,d)),'box certificate disagreement')
    ex=metrics(y,d);bo=metrics(y,bc)
    return dict(exact=ex,box=bo,exact_mean_width=sum(u-l for l,u in z)/den/len(z),
        box_mean_width=sum(u-l for l,u in bx)/den/len(z),fixed_ba=[str(v) for v in ba_bounds(y,z,(0,0))],full_data_flip=0)
def run(a):
    models,roles,probes=load(a);m=next(m for m in models if m['model']==a.model)
    plan=json.loads(a.masks.read_text());require(plan['models_sha256']==MODEL_SHA,'mask model mismatch')
    masks=[v for v in plan['rows'] if v['model']==a.model];expected=len(FAMILIES)*len(KS)*30;require(len(masks)==expected,'wrong mask count')
    require(len({(v['family'],v['k'],v['rep']) for v in masks})==expected,'duplicate scenario')
    require(all(v['family'] in FAMILIES and v['k'] in KS and 0<=v['rep']<30 and len(set(v['mask']))==v['k'] and all(0<=j<100 for j in v['mask']) for v in masks),'invalid masks')
    rt=[r for r in roles if r['role'].startswith('target_')];data,qc=matrix(a.matrix,'target',set(probes),rt)
    require(qc['nonfinite']==0,'common clean panel unavailable')
    X=np.column_stack([data[p] for p in probes]);y=labels(rt).tolist();refs=[i for i,r in enumerate(rt) if r['role']=='target_reference'];ev=[i for i,r in enumerate(rt) if r['role']=='target_evaluation'];ey=[y[i] for i in ev]
    oracle=rational(a.rational);weights=m['weights'];b=m['bias'];w,bias,den=scaled(weights,b)
    env=[Q(x)*den for x in m['source_calibration_negative_envelope']];require(all(x.denominator==1 for x in env),'envelope scale mismatch');a0,b0=map(int,env)
    groups=[groups_for(x) for x in X];base=bias+sum(w)*(len(w)+1)
    clean=[bias+lower2(blocks_for(g,[True]*len(w),w),[]) for g in groups]
    for x,v in zip(X,clean):require(Q(v,den)==exact_score(weights,b,x),'clean score mismatch')
    a.out.mkdir(parents=True,exist_ok=False);summaries=[];checked=0
    with gzip.open(a.out/'score_cases.csv.gz','wt',newline='') as f:
        writer=csv.writer(f);writer.writerow(['family','k','rep','gsm','label','role','lower_numerator','upper_numerator','box_lower_numerator','box_upper_numerator','clean_numerator'])
        for scenario in masks:
            t0=time.perf_counter();mask=scenario['mask'];known=[j not in mask for j in range(len(w))]
            miss=sorted([w[j] for j in mask],reverse=True);negmiss=sorted([-w[j] for j in mask],reverse=True);rad=box_radius(w,known)
            z=[];bx=[];gaps=[]
            for i,g in enumerate(groups):
                blocks=blocks_for(g,known,w);e,box=evaluate_one(blocks,miss,negmiss,bias,base,rad)
                require(box[0]<=e[0]<=clean[i]<=e[1]<=box[1],'containment failed');z.append(e);bx.append(box)
                if i in refs:gaps.append(gap(blocks,miss))
                if i in refs or i==ev[scenario['rep']%len(ev)]:
                    x=X[i].copy();x[mask]=np.nan
                    require(tuple(Q(v,den) for v in e)==oracle.rank_bounds(weights,x.tolist(),b),'rational oracle mismatch')
                    if i in refs:require(Q(gaps[-1],den)==oracle.half_gap_bound(weights,x.tolist()),'gap mismatch')
                    checked+=1
            elapsed=time.perf_counter()-t0
            ez=[z[i] for i in ev];cut=(max(z[i][0]-b0 for i in refs),min(z[i][1]-a0 for i in refs))
            status='infeasible' if cut[0]>cut[1] else 'exact' if max(gaps)<=b0-a0 else 'outer_only'
            shared=None
            if status!='infeasible':
                ex=ba_bounds(ey,ez,cut);ind=independent(ey,ez,cut)
                require(ex==oracle.balanced_accuracy_bounds(ey,ez,cut),'BA oracle mismatch')
                require(ind[0]<=ex[0]<=ex[1]<=ind[1],'BA containment failed')
                shared=dict(ba=[str(v) for v in ex],independent_ba=[str(v) for v in ind],width=float(ex[1]-ex[0]),independent_width=float(ind[1]-ind[0]),metrics=metrics(ey,[call(v,cut) for v in ez]))
            rec=dict(**scenario,**stat(y,z,bx,clean,den),shared_status=status,shared=shared,elapsed_seconds=elapsed)
            summaries.append(rec)
            writer.writerows((scenario['family'],scenario['k'],scenario['rep'],r['gsm'],y[i],r['role'],*z[i],*bx[i],clean[i]) for i,r in enumerate(rt))
    ag=[]
    for family in FAMILIES:
        for k in KS:
            rows=[v for v in summaries if v['family']==family and v['k']==k];n=sum(v['exact']['n'] for v in rows)
            out=dict(family=family,k=k,scenarios=len(rows),score_cases=n,shared_status=dict(Counter(v['shared_status'] for v in rows)))
            for method in ('exact','box'):
                ac=sum(v[method]['accepted'] for v in rows);wr=sum(v[method]['wrong'] for v in rows)
                out[method]=dict(accepted=ac,wrong=wr,coverage=ac/n,selective_error=wr/ac if ac else None,correct_coverage=(ac-wr)/n,
                    mean_width=sum(v[method+'_mean_width'] for v in rows)/len(rows))
            ss=[v['shared'] for v in rows if v['shared'] is not None]
            out['shared_mean_width']=sum(v['width'] for v in ss)/len(ss) if ss else None
            out['independent_mean_width']=sum(v['independent_width'] for v in ss)/len(ss) if ss else None
            out['full_data_flip']=sum(v['full_data_flip'] for v in rows)
            out['seconds']=sum(v['elapsed_seconds'] for v in rows);ag.append(out)
    # Separate one-call Python heap diagnostic; not process RSS or native allocations.
    mask=masks[0]['mask'];known=[j not in mask for j in range(len(w))];miss=sorted([w[j] for j in mask],reverse=True)
    tracemalloc.start();evaluate_one(blocks_for(groups[0],known,w),miss,sorted([-v for v in miss],reverse=True),bias,base,box_radius(w,known));_,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
    report=dict(status='controlled_masks_complete',model=a.model,denominator=str(den),mask_sha256=sha(a.masks),models_sha256=MODEL_SHA,scenarios=len(summaries),score_cases=len(summaries)*len(rt),rational_oracle_checks=checked,python_heap_single_case_peak_bytes=peak,aggregate=ag,
        limitations=['common-mask repeated profile observations, not iid','integer solver independently matched pinned rational on two references and one evaluation specimen per scenario, not all endpoints','runtime includes checks and box radius; no speedup claim','pathway and disconnected-set experiments not included'])
    write_json(a.out/'scenarios.json',summaries);write_json(a.out/'summary.json',report);print(json.dumps(report,allow_nan=False))
def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['plan','run']);p.add_argument('--mapping',type=Path,required=True);p.add_argument('--models',type=Path,required=True);p.add_argument('--matrix',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--masks',type=Path);p.add_argument('--model',choices=NAMES);p.add_argument('--rational',type=Path);a=p.parse_args()
    if a.mode=='plan':mask_plan(a)
    else:run(a)
if __name__=='__main__':main()
