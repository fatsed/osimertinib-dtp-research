"""Frozen MILE v1 fit/evaluation. Source fit completes before target expression retrieval."""
import argparse,csv,gzip,hashlib,importlib.util,json,sys,time,warnings
from collections import Counter
from fractions import Fraction as Q
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.exceptions import ConvergenceWarning
from mile_metadata import read_header
ROOT=Path(__file__).resolve().parents[2]
PIN=json.loads((ROOT/'research/independent_benchmarks/results/mile_mapping_2026-12-10.json').read_text())['result']
SEED=20261128
UNIVERSES=('common','source_full')
def require(c,msg):
    if not c: raise ValueError(msg)
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def write_json(p,obj):
    with p.open('x') as f:json.dump(obj,f,indent=2,allow_nan=False);f.write('\n')
def write_csv(p,rows):
    with p.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def csvrows(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def inputs(d):
    for n,h in PIN['files'].items():require(sha(d/n)==h,'mapping digest changed: '+n)
    return {u:csvrows(d/(u+'_mapping.csv')) for u in UNIVERSES},csvrows(d/'sample_roles.csv')
def matrix(path,stage,wanted,roles):
    """Parse numeric fields only for frozen candidate probes and eligible profiles."""
    pin=PIN[stage]; ids=[r['gsm'] for r in roles]; data={}; digest=hashlib.sha256(); seen=set(); ended=False
    with gzip.open(path,'rb') as stream:
        fields,h,_=read_header(stream)
        require(h==pin['header_sha256'],'header digest changed')
        allids=fields['!Sample_geo_accession'][0]
        header=next(csv.reader([stream.readline().decode().rstrip('\r\n')],delimiter='\t'))
        require(header==['ID_REF',*allids],'column mismatch')
        loc={g:i for i,g in enumerate(allids)}
        cols=np.array([loc[g] for g in ids],int)
        for line in stream:
            digest.update(line)
            if line.strip()==b'!series_matrix_table_end':ended=True;break
            probe,sep,rest=line.partition(b'\t'); probe=probe.decode().strip('"')
            require(bool(sep) and probe not in seen,'invalid probe row');seen.add(probe)
            require(rest.count(b'\t')==len(allids)-1,'row width mismatch')
            if probe not in wanted:continue
            raw=rest.rstrip(b'\r\n').split(b'\t')
            vals=[]
            for j in cols:
                v=raw[j].strip().strip(b'"')
                if v.lower() in (b'',b'na',b'n/a',b'null',b'nan',b'--',b'---'):vals.append(np.nan)
                else:vals.append(float(v))
            data[probe]=np.array(vals,float)
    require(ended and len(seen)==pin['rows'] and digest.hexdigest()==pin['matrix_body_sha256'],'matrix body changed')
    require(set(data)==wanted,'mapped probe absent')
    M=np.column_stack(list(data.values()))
    qc=dict(profiles=len(ids),parsed_probes=len(data),numeric_fields=int(M.size),
            nonfinite=int((~np.isfinite(M)).sum()),profiles_with_nonfinite=int((~np.isfinite(M)).any(axis=1).sum()),
            constant_probes=int(np.sum(np.all(M==M[0],axis=0))),
            matrix_body_sha256=digest.hexdigest(),role_counts=dict(Counter(r['role']+'_'+r['lineage'] for r in roles)))
    return data,qc
def labels(rows):return np.array([int(r['lineage']=='AML') for r in rows],int)
def normalized(x):return rankdata(x,axis=1,method='average')/x.shape[1]
def exact_score(w,b,x):
    # Ranks are integer/half-integer, not rounded normalized floats.
    ranks=rankdata(x,method='average')
    return Q(float(b))+sum((Q(float(a))*Q(float(r)) for a,r in zip(w,ranks)),Q(0))/len(w)
def ba(y,pred):
    y=list(map(int,y));pred=list(map(bool,pred));p=sum(y);n=len(y)-p
    return Q(sum(a and b for a,b in zip(y,pred)),2*p)+Q(sum(not a and not b for a,b in zip(y,pred)),2*n)
def pair(v):return [str(x) for x in v]
def model_fit(args):
    mappings,roles=inputs(args.mapping);rs=[r for r in roles if r['role'].startswith('source_')]
    wanted={r['source_probe'] for m in mappings.values() for r in m}
    data,qc=matrix(args.matrix,'source',wanted,rs)
    require(qc['nonfinite']==0,'source candidate universe has nonfinite data; stop before fitting')
    train=np.array([r['role']=='source_train' for r in rs]);cal=~train;y=labels(rs)
    require(min(Counter(y[train]).values())>=50 and min(Counter(y[cal]).values())>=50,'class counts failed')
    models=[]
    for u,rows in mappings.items():
        genes=[int(r['entrez']) for r in rows]
        X=np.column_stack([data[r['source_probe']] for r in rows])
        ranks=normalized(X[train]);d=np.abs(ranks[y[train]==1].mean(0)-ranks[y[train]==0].mean(0))
        ix=sorted(range(len(genes)),key=lambda i:(-float(d[i]),genes[i]))[:100]
        panel=[{'entrez':genes[i],'source_probe':rows[i]['source_probe']} for i in ix]
        xp=X[:,ix];R=normalized(xp);rt=R[train];yt=y[train]
        fits=[]
        with warnings.catch_warnings():
            warnings.simplefilter('error',ConvergenceWarning)
            for name,est in [('logistic',LogisticRegression(C=1,solver='liblinear',class_weight='balanced',random_state=SEED,max_iter=10000)),
                ('linear_svm',LinearSVC(C=1,dual=False,class_weight='balanced',random_state=SEED,max_iter=10000))]:
                est.fit(rt,yt);fits.append((name,est.coef_[0],float(est.intercept_[0])))
        m1=rt[yt==1].mean(0);m0=rt[yt==0].mean(0)
        fits.append(('nearest_centroid',m1-m0,float(-(m1-m0)@((m1+m0)/2))))
        for name,w,b in fits:
            require(np.isfinite(w).all() and np.isfinite(b),'invalid coefficient')
            s=[exact_score(w,b,x) for x in xp[cal]]
            neg=[z for z,l in zip(s,y[cal]) if not l]
            models.append(dict(universe=u,model=name,panel=panel,weights=w.tolist(),bias=b,
                source_calibration_negative_envelope=pair((min(neg),max(neg))),
                calibration_ba=float(ba(y[cal],[v>0 for v in s]))))
    args.out.mkdir(parents=True,exist_ok=False)
    obj=dict(status='source_only_frozen_models',seed=SEED,source_qc=qc,mapping_sha256=PIN['files'],models=models,
             limitations=['represented binary weights; calibration envelope empirical','profile split, not patient/center grouping'])
    write_json(args.out/'models.json',obj)
    print(json.dumps(dict(status=obj['status'],source_qc=qc,models=[dict(universe=m['universe'],model=m['model'],calibration_ba=m['calibration_ba']) for m in models]),allow_nan=False))
def rational(path):
    b=path.read_bytes();h=hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()
    require(h=='f06bcaa18030327c6d7e4c892fa3c58ff413be14','rational blob mismatch')
    spec=importlib.util.spec_from_file_location('pinned_rational',path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def call(z,cut=(0,0)):return 1 if z[0]>cut[1] else -1 if z[1]<=cut[0] else 0
def metrics(y,dec):
    y=list(map(int,y));n=len(y);accepted=sum(c!=0 for c in dec);correct=sum(c!=0 and (c==1)==bool(l) for c,l in zip(dec,y));wrong=accepted-correct
    return dict(n=n,accepted=accepted,wrong=wrong,coverage=accepted/n,correct_coverage=correct/n,selective_error=wrong/accepted if accepted else None)
def independent(y,z,cut):
    a,b=cut
    return ba(y,[l>b if t else u>a for t,(l,u) in zip(y,z)]),ba(y,[u>a if t else l>b for t,(l,u) in zip(y,z)])
def box_exact(w,b,x,cache):
    # Pairwise independent relaxation, using exact represented weights and average observed ranks.
    p=len(w);known=tuple(np.flatnonzero(np.isfinite(x)).tolist());ks=set(known)
    if known not in cache:
        cache[known]=sum((abs(w[i]-w[j]) for i in range(p) for j in range(i+1,p) if i not in ks or j not in ks),Q(0))/(2*p)
    ranks=rankdata(x[list(known)],method='average')
    center=b+sum(w,Q(0))*Q(p+1,2*p)+sum((w[i]*(2*Q(float(r))-len(known)-1) for i,r in zip(known,ranks)),Q(0))/(2*p)
    rad=cache[known];return center-rad,center+rad
def evaluate(args):
    mappings,roles=inputs(args.mapping);rt=[r for r in roles if r['role'].startswith('target_')]
    frozen=json.loads(args.models.read_text());require(frozen['mapping_sha256']==PIN['files'],'model mapping mismatch')
    require(len(frozen['models'])==6,'expected six frozen affine models')
    solver=rational(args.rational)
    want={r['target_probe'] for m in mappings.values() for r in m if r['target_probe']}
    data,qc=matrix(args.matrix,'target',want,rt)
    y=labels(rt);require(min(Counter(y).values())>=50,'class count failed')
    refs=[i for i,r in enumerate(rt) if r['role']=='target_reference'];ev=[i for i,r in enumerate(rt) if r['role']=='target_evaluation']
    require(len(refs)==2 and not y[refs].any(),'reference roles invalid')
    summaries=[];score_rows=[]
    for m in frozen['models']:
        u=m['universe'];by={int(r['entrez']):r for r in mappings[u]};panel=m['panel']
        require(len(panel)==100 and len({p['entrez'] for p in panel})==100,'invalid panel')
        for p in panel:require(p['source_probe']==by[p['entrez']]['source_probe'],'panel mapping mismatch')
        probes=[by[p['entrez']]['target_probe'] for p in panel]
        X=np.column_stack([data[p] if p else np.full(len(rt),np.nan) for p in probes]);X[~np.isfinite(X)]=np.nan
        w=m['weights'];b=m['bias'];qw=list(map(Q,w));qb=Q(b);cache={}
        z=[];boxes=[];gaps=[];t0=time.perf_counter()
        for x in X:
            z.append(solver.rank_bounds(w,x.tolist(),b));gaps.append(solver.half_gap_bound(w,x.tolist()))
        rational_seconds=time.perf_counter()-t0;t0=time.perf_counter()
        for x,e in zip(X,z):
            box=box_exact(qw,qb,x,cache);require(box[0]<=e[0]<=e[1]<=box[1],'box containment failed');boxes.append(box)
        box_seconds=time.perf_counter()-t0
        dec=[call(v) for v in z];bc=[call(v) for v in boxes]
        clean=[exact_score(w,b,x) if np.isfinite(x).all() else None for x in X]
        for v,e,c in zip(clean,z,dec):
            if v is not None:require(e==(v,v) and c!=0 and (c==1)==(v>0),'clean equality failed')
        a,b0=map(Q,m['source_calibration_negative_envelope'])
        cut=(max(z[i][0]-b0 for i in refs),min(z[i][1]-a for i in refs))
        status='infeasible' if cut[0]>cut[1] else 'exact' if all(gaps[i]<=b0-a for i in refs) else 'outer_only'
        ez=[z[i] for i in ev];ey=y[ev];shared=None
        if status!='infeasible':
            ex=solver.balanced_accuracy_bounds(ey.tolist(),ez,cut);ind=independent(ey,ez,cut)
            require(ind[0]<=ex[0]<=ex[1]<=ind[1],'BA containment failed')
            shared=dict(ba_bounds=pair(ex),ba_width=float(ex[1]-ex[0]),independent_ba_bounds=pair(ind),
                        independent_ba_width=float(ind[1]-ind[0]),metrics=metrics(ey,[call(v,cut) for v in ez]))
        complete=sum(v is not None for v in clean)
        fixed=solver.balanced_accuracy_bounds(y.tolist(),z,(0,0))
        rec=dict(universe=u,model=m['model'],mapped_genes=sum(bool(p) for p in probes),
            unmapped_genes=sum(not p for p in probes),nonfinite_mapped_values=int(np.isnan(X[:,[bool(p) for p in probes]]).sum()),
            full_panel_observed_profiles=complete,clean_ba=float(ba(y,[v>0 for v in clean])) if complete==len(y) else None,
            calibration_ba=m['calibration_ba'],exact=metrics(y,dec),box=metrics(y,bc),
            fixed_ba_bounds=pair(fixed),exact_mean_width=float(sum((u-l for l,u in z),Q(0))/len(z)),
            box_mean_width=float(sum((u-l for l,u in boxes),Q(0))/len(z)),
            full_data_flip=sum(v is not None and c!=0 and (c==1)!=(v>0) for v,c in zip(clean,dec)) if complete else None,
            shared_status=status,shared_cutoff=pair(cut),reference_half_gaps=pair([gaps[i] for i in refs]),shared=shared,
            runtime_seconds={'rational_bounds_and_gaps':rational_seconds,'exact_box':box_seconds})
        summaries.append(rec)
        for i,(r,e,bx) in enumerate(zip(rt,z,boxes)):
            score_rows.append(dict(universe=u,model=m['model'],gsm=r['gsm'],role=r['role'],label=int(y[i]),
                missing=int(np.isnan(X[i]).sum()),exact_lower=str(e[0]),exact_upper=str(e[1]),box_lower=str(bx[0]),box_upper=str(bx[1]),
                exact_call=dec[i],box_call=bc[i],clean_score=str(clean[i]) if clean[i] is not None else '',
                shared_call=call(e,cut) if status!='infeasible' and i in ev else ''))
    args.out.mkdir(parents=True,exist_ok=False)
    write_csv(args.out/'scores.csv',score_rows)
    report=dict(status='exploratory_identifier_level_frozen_transfer',frozen_models_sha256=sha(args.models),target_qc=qc,results=summaries,
        limitations=['no patient/center identity verification or probe sequence equivalence','missingness not a model for measurement shift','outer_only shared results conservative; infeasible has no BA','not clinical validation; no tuning or inferential confidence intervals'])
    write_json(args.out/'summary.json',report);print(json.dumps(report,allow_nan=False))
def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['fit','evaluate']);p.add_argument('--mapping',type=Path,required=True);p.add_argument('--matrix',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--models',type=Path);p.add_argument('--rational',type=Path);a=p.parse_args()
    if a.mode=='fit':model_fit(a)
    else:evaluate(a)
if __name__=='__main__':main()
