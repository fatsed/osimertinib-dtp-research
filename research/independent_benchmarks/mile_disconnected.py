"""Real frozen common-panel reference stress: exact union vs its interval hull."""
import argparse,json,sys,time
from fractions import Fraction as Q
from pathlib import Path
import numpy as np
from mile_affine import inputs,matrix,labels,require,rational,write_json
from mile_masks import load,scaled,groups_for,blocks_for,lower2,MODEL_SHA,SEED,NAMES
def encode(x,mask):
    order={float(v):i for i,v in enumerate(sorted(set(x)))}
    return [None if i in mask else order[float(v)] for i,v in enumerate(x)]
def main():
    p=argparse.ArgumentParser();p.add_argument('--mapping',type=Path,required=True);p.add_argument('--models',type=Path,required=True);p.add_argument('--matrix',type=Path,required=True);p.add_argument('--rational',type=Path,required=True);p.add_argument('--disconnected',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    sys.path.insert(0,str(a.disconnected))
    from disconnected_threshold import feasible_union,intersect
    from disconnected_ba import disconnected_ba_bounds
    from threshold_successor import Reference,cell_ba
    models,roles,probes=load(a);rt=[r for r in roles if r['role'].startswith('target_')]
    data,qc=matrix(a.matrix,'target',set(probes),rt);require(qc['nonfinite']==0,'clean panel required')
    X=np.column_stack([data[p] for p in probes]);y=labels(rt).tolist();refs=[i for i,r in enumerate(rt) if r['role']=='target_reference'];ev=[i for i,r in enumerate(rt) if r['role']=='target_evaluation'];ey=[y[i] for i in ev]
    require(len(refs)==2 and not any(y[i] for i in refs),'reference roles')
    oracle=rational(a.rational);rows=[]
    for m in models:
        w,bias,den=scaled(m['weights'],m['bias']);env=[Q(v)*den-bias for v in m['source_calibration_negative_envelope']]
        require(all(v.denominator==1 for v in env),'envelope scale');a0,b0=map(int,env)
        # Keep the empirical envelope as control. Point envelope uses the frozen
        # minimum source-negative score; artificial stress, not plausible transport.
        for k in (1,2):
            for rep in range(5):
                rng=np.random.default_rng(np.random.SeedSequence([SEED,5,k,rep]));mask=set(rng.choice(100,k,replace=False).tolist());known=[i not in mask for i in range(100)]
                miss=sorted([w[i] for i in mask],reverse=True);neg=sorted([-v for v in miss],reverse=True)
                z=[]
                for i in ev:
                    blocks=blocks_for(groups_for(X[i]),known,w);z.append((lower2(blocks,miss),-lower2([(n,-c) for n,c in blocks],neg)))
                for kind,aa,bb in [('empirical',a0,b0),('point_stress',a0,a0)]:
                    unions=[];rr=[];times=[]
                    for i in refs:
                        x=encode(X[i],mask);t=time.perf_counter();u=feasible_union(w,x,aa,bb);times.append(time.perf_counter()-t)
                        ref=Reference(w,x,aa,bb);rr.append(ref);unions.append(u)
                        xx=X[i].copy();xx[list(mask)]=np.nan;lo,hi=oracle.rank_bounds(m['weights'],xx.tolist(),m['bias'])
                        require((Q(u[0][0]+bb+bias,den),Q(u[-1][1]+aa+bias,den))==(lo,hi),'union hull mismatch')
                    for nr in (1,2):
                        u=unions[0] if nr==1 else intersect(*unions)
                        outer=(max(v[0][0] for v in unions[:nr]),min(v[-1][1] for v in unions[:nr]))
                        exact=disconnected_ba_bounds(ey,z,u)
                        hull=None if outer[0]>outer[1] else disconnected_ba_bounds(ey,z,[outer])
                        require(exact is None or hull is not None and hull[0][0]<=exact[0][0]<=exact[0][1]<=hull[0][1],'hull BA containment')
                        # Successor check of a fixed small evaluation subset, not full-cohort timing.
                        sub=[ev.index(i) for i in ev[:8]];sy=[ey[i] for i in sub];sz=[z[i] for i in sub]
                        if len(set(sy))<2:
                            sub=[ey.index(0),ey.index(1)];sy=[ey[i] for i in sub];sz=[z[i] for i in sub]
                        expected=disconnected_ba_bounds(sy,sz,u)
                        # Avoid recursive search on 100 genes: compare successor only at k=1.
                        checked=False
                        if k==1:
                            actual=cell_ba(sy,sz,rr[:nr]);require((None if actual is None else actual[0])==(None if expected is None else expected[0]),'successor subset mismatch');checked=True
                        rows.append(dict(model=m['model'],k=k,rep=rep,mask=sorted(mask),envelope=kind,references=nr,components=len(u),outer_nonempty=outer[0]<=outer[1],exact_ba=None if exact is None else list(map(str,exact[0])),outer_ba=None if hull is None else list(map(str,hull[0])),union_seconds=sum(times[:nr]),successor_subset_checked=checked))
    a.out.mkdir(parents=True,exist_ok=False);write_json(a.out/'cases.json',rows)
    ag=[]
    for kind in ('empirical','point_stress'):
        for nr in (1,2):
            v=[r for r in rows if r['envelope']==kind and r['references']==nr];ag.append(dict(envelope=kind,references=nr,n=len(v),disconnected=sum(r['components']>1 for r in v),empty=sum(not r['components'] for r in v),false_feasible_outer=sum(not r['components'] and r['outer_nonempty'] for r in v),strict_ba_tightening=sum(r['exact_ba'] is not None and r['exact_ba']!=r['outer_ba'] for r in v),max_components=max(r['components'] for r in v),successor_subset_checks=sum(r['successor_subset_checked'] for r in v)))
    report=dict(status='disconnected_real_weight_stress_complete',models_sha256=MODEL_SHA,scenarios=len(rows),aggregate=ag,limitations=['point envelope artificial stress, not empirical clinical calibration','one-reference results use first frozen reference only; evaluation excludes both','successor check restricted to small subsets at k=1; no full-cohort runtime claim','small k only; exponential worst case'])
    write_json(a.out/'summary.json',report);print(json.dumps(report))
if __name__=='__main__':main()
