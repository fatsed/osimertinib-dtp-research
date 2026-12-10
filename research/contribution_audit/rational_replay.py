"""Audit represented affine coefficients on historical inputs; never overwrite results."""
import argparse, csv, hashlib, json, sys, time, tracemalloc
from collections import defaultdict
from fractions import Fraction as Q
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'research'/p) for p in ('base_study','rank_completion')]
import washout_gate as w
from rankcert.rational import rank_bounds, half_gap_bound, balanced_accuracy_bounds
from rankcert.classical import chain_bounds, gap_bound
from rank_certificate import bounds as dp
from fast_rank_certificate import bounds as hull
from rankcert.shared_threshold import checked_cutoff_interval, ba_bounds, calls

METHODS={'rational':rank_bounds,'hull':hull,'chain':chain_bounds,'dp':dp}
def q(x): return Q(float(x))
def exact_call(z,cut=(0,0)): return 1 if z[0]>cut[1] else -1 if z[1]<=cut[0] else 0
def old_call(z,cut=(0,0)):
    t=Q.from_float(1e-9)
    return 1 if z[0]>cut[1]+t else -1 if z[1]<cut[0]-t else 0
def check(path,expected):
    with path.open('rb') as f: got=hashlib.file_digest(f,'sha256').hexdigest()
    if got!=expected: raise ValueError(f'checksum mismatch: {path}')
    return got
def sfrac(z): return [str(v) for v in z]
def fpair(z): return [float(v) for v in z]
class Audit:
    def __init__(self):
        self.rows=[]; self.cohorts=[]; self.runtime=defaultdict(list); self.memory=defaultdict(list)
    def sample(self,tag,k,rep,sample,label,weight,x,bias,clean=None):
        weight=list(map(float,weight)); x=[None if v is None or np.isnan(v) else float(v) for v in x]; bias=float(bias)
        fx=np.array([np.nan if v is None else v for v in x]); fw=np.array(weight)
        args={'rational':(weight,x,bias),**{m:(fw,fx,bias) for m in METHODS if m!='rational'}}
        z={}
        for m,fn in METHODS.items():
            t=time.perf_counter_ns(); z[m]=fn(*args[m]); self.runtime[m].append(time.perf_counter_ns()-t)
            # Separate memory pass, first case for each missingness bucket per dataset.
            key=(tag,k,m)
            if key not in self.memory:
                tracemalloc.start()
                try: fn(*args[m]); self.memory[key].append(tracemalloc.get_traced_memory()[1])
                finally: tracemalloc.stop()
        e=z['rational']; row=dict(dataset=tag,k=k,rep=rep,sample=sample,label=int(label),
            exact_lower=str(e[0]),exact_upper=str(e[1]),rational_call=exact_call(e),
            rational_legacy_call=old_call(e),rational_width=float(e[1]-e[0]),
            max_input_numerator_bits=max(q(v).numerator.bit_length() for v in weight+[bias]),
            max_input_denominator_bits=max(q(v).denominator.bit_length() for v in weight+[bias]),
            max_output_numerator_bits=max(v.numerator.bit_length() for v in e),
            max_output_denominator_bits=max(v.denominator.bit_length() for v in e))
        if clean is not None:
            clean=rank_bounds(weight,list(map(float,clean)),bias)[0]
            row['exact_clean']=str(clean)
            if not e[0]<=clean<=e[1]: raise AssertionError('exact containment failed')
        for m in ('hull','chain','dp'):
            l,u=map(q,z[m]); row.update({m+'_lower':float(l),m+'_upper':float(u),
                m+'_lower_error':float(l-e[0]),m+'_upper_error':float(u-e[1]),
                m+'_lower_inward':int(l>e[0]),m+'_upper_inward':int(u<e[1]),
                m+'_strict_call':exact_call((l,u)),m+'_legacy_call':old_call((l,u))})
            if max(abs(l-e[0]),abs(u-e[1]))>Q.from_float(1e-9): row[m+'_large_error']=1
            else: row[m+'_large_error']=0
        self.rows.append(row)
        return e,z['hull'],half_gap_bound(weight,x),gap_bound(fw,fx)
    def cohort(self,tag,k,rep,group,items,refs,ev,labels,envelope,exact_envelope=None):
        e,h,g,fg=map(list,zip(*items)); a,b=map(q,envelope)
        cut=(max(e[i][0]-b for i in refs),min(e[i][1]-a for i in refs))
        status='infeasible' if cut[0]>cut[1] else 'exact' if all(g[i]<=b-a for i in refs) else 'outer_only'
        fc,fs=checked_cutoff_interval([h[i] for i in refs],envelope,[fg[i] for i in refs])
        yy=[int(labels[i]) for i in ev]
        rec=dict(dataset=tag,k=k,rep=rep,group=group,rational_status=status,float_status=fs,
                 rational_cut=sfrac(cut),float_cut=fpair(fc),
                 cut_max_error=max(float(abs(q(v)-u)) for v,u in zip(fc,cut)),
                 rational_ba=None,float_ba=None,ba_max_error=None,
                 rational_calls=None,float_calls=None,legacy_call_disagreements=None)
        if exact_envelope is not None:
            aa,bb=exact_envelope
            rec['exact_recomputed_source_envelope']=sfrac((aa,bb))
            rec['represented_source_envelope']=sfrac((a,b))
            rec['recomputed_cut']=sfrac((max(e[i][0]-bb for i in refs),min(e[i][1]-aa for i in refs)))
        if status!='infeasible':
            ez=[e[i] for i in ev]; rec['rational_ba']=sfrac(balanced_accuracy_bounds(yy,ez,cut))
            rec['rational_calls']=[exact_call(z,cut) for z in ez]
        if fs!='infeasible':
            hz=[h[i] for i in ev]; rec['float_ba']=fpair(ba_bounds(yy,hz,fc)[0]); rec['float_calls']=calls(hz,fc).tolist()
        if rec['rational_ba'] is not None and rec['float_ba'] is not None:
            rec['ba_max_error']=max(float(abs(Q(u)-q(v))) for u,v in zip(rec['rational_ba'],rec['float_ba']))
            rec['legacy_call_disagreements']=sum(old_call(e[i],cut)!=v for i,v in zip(ev,rec['float_calls']))
        self.cohorts.append(rec)
    def write(self,out,provenance):
        out.mkdir(parents=True,exist_ok=False)
        for name,rows in [('scores',self.rows),('cohorts',self.cohorts)]:
            if not rows: continue
            fields=sorted(set().union(*(r.keys() for r in rows)))
            with (out/(name+'.csv')).open('x',newline='') as f:
                wr=csv.DictWriter(f,fieldnames=fields);wr.writeheader()
                for r in rows: wr.writerow({k:json.dumps(v) if isinstance(v,(list,dict)) else v for k,v in r.items()})
        summary={}
        for tag,k in sorted({(r['dataset'],r['k']) for r in self.rows}):
            rr=[r for r in self.rows if r['dataset']==tag and r['k']==k]
            summary[f'{tag}/{k}']={'n':len(rr),'exact_accepted':sum(r['rational_call']!=0 for r in rr),
                'legacy_accepted':sum(r['rational_legacy_call']!=0 for r in rr),
                'methods':{m:{'max_abs_error':max(max(abs(r[m+'_lower_error']),abs(r[m+'_upper_error'])) for r in rr),
                'inward_lower':sum(r[m+'_lower_inward'] for r in rr),'inward_upper':sum(r[m+'_upper_inward'] for r in rr),
                'strict_disagreements':sum(r[m+'_strict_call']!=r['rational_call'] for r in rr),
                'legacy_disagreements':sum(r[m+'_legacy_call']!=r['rational_legacy_call'] for r in rr),
                'large_error_cases':sum(r[m+'_large_error'] for r in rr)} for m in ('hull','chain','dp')}}
        report=dict(provenance=provenance,score_cases=len(self.rows),cohort_cases=len(self.cohorts),summary=summary,
            status_counts={s:sum(r['rational_status']==s for r in self.cohorts) for s in ('exact','outer_only','infeasible')},
            status_disagreements=sum(r['rational_status']!=r['float_status'] for r in self.cohorts),
            max_cut_error=max((r['cut_max_error'] for r in self.cohorts),default=0),
            max_ba_error=max((r['ba_max_error'] for r in self.cohorts if r['ba_max_error'] is not None),default=0),
            shared_legacy_call_disagreements=sum(r['legacy_call_disagreements'] or 0 for r in self.cohorts),
            runtime_ns={m:{'total':sum(v),'median':float(np.median(v)),'n':len(v)} for m,v in self.runtime.items()},
            memory_tracemalloc_bytes={'/'.join(map(str,k)):v[0] for k,v in self.memory.items()},
            max_bits={k:max(r[k] for r in self.rows) for k in ('max_input_numerator_bits','max_input_denominator_bits','max_output_numerator_bits','max_output_denominator_bits')})
        (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        print(json.dumps(report,allow_nan=False))
def source(a,src,manifest):
    X,y,g,genes,names=w.read_inputs(src,manifest); primary=np.isin(y,w.STATES[:3])
    saved=json.loads((ROOT/'results/replay/fresh-2026-12-09/source/shared.json').read_text())
    rng=np.random.default_rng(20261128)
    for line in sorted(set(g)):
        tr=(g!=line)&primary; te=(g==line)&primary
        p=w.panel(X[tr],y[tr],g[tr],'protected'); R=rankdata(X[:,p],axis=1)/len(p)
        sc=StandardScaler().fit(R[tr]); Z=sc.transform(R); B,H,K=w.geometry(Z[tr],y[tr],g[tr]); P=w.root_inverse(K)
        lr=LogisticRegression(C=.01,solver='liblinear',class_weight='balanced',max_iter=3000,random_state=42).fit(Z[tr]@P,y[tr]=='DTP')
        weight=(P@lr.coef_[0])/sc.scale_; bias=float(lr.intercept_[0]-weight@sc.mean_)
        for i in np.flatnonzero(te):
            for k in (7,10,20,30):
                for rep in range(20):
                    x=X[i,p].copy(); x[rng.choice(100,k,False)]=np.nan
                    a.sample('source_solver',k,rep,str(names[i]),y[i]=='DTP',weight,x,bias,X[i,p])
        score=R@weight+bias; controls=np.flatnonzero(tr&(y=='Control'))
        env=(float(score[controls].min()),float(score[controls].max()))
        er=[rank_bounds(weight.tolist(),X[i,p].tolist(),bias)[0] for i in controls]
        refs=np.flatnonzero(te&(y=='Control')); refs=refs[np.argsort(names[refs])][:2]
        ev=np.flatnonzero(te&~np.isin(np.arange(len(y)),refs)); ids=np.r_[refs,ev]; labels=[int(y[i]=='DTP') for i in ids]
        fold=next(f for f in saved['folds'] if f['line']==line)
        assert list(names[refs])==fold['references'] and list(names[ev])==fold['eval_samples']
        assert np.allclose(env,fold['source_envelope'],rtol=0,atol=1e-9)
        for r in saved['rows']:
            if r['line']!=line: continue
            items=[]
            for i in ids:
                x=X[i,p].copy(); x[r['mask']]=np.nan
                items.append(a.sample('source_shared',r['k'],r['rep'],str(names[i]),y[i]=='DTP',weight,x,bias,X[i,p]))
            a.cohort('source_shared',r['k'],r['rep'],line,items,[0,1],list(range(2,len(ids))),labels,env,(min(er),max(er)))
    assert sum(r['dataset']=='source_solver' for r in a.rows)==2880 and len(a.cohorts)==604
def target(a,src,tgt):
    from external_gate import freeze,read_target,IDS
    from alias_transfer_audit import ALIASES
    import pandas as pd
    m=freeze(src); t=read_target(tgt); weight=m['weights']; bias=m['bias']; genes=m['genes']
    corrected={k:{**v,**{a:v[c] for a,c in ALIASES.items()}} for k,v in t.items()}
    d=pd.read_csv(src,sep='\t').set_index('gene'); x=d.loc[genes,m['training_columns']].to_numpy().T
    s=rankdata(x,axis=1)@np.array(weight)/len(genes)+bias
    ids=[i for i,c in enumerate(m['training_columns']) if '_DMSO_' in c]
    env=(float(s[ids].min()),float(s[ids].max())); er=[rank_bounds(weight,x[i].tolist(),bias)[0] for i in ids]
    labels=[int(i>=6) for i in range(9)]
    for tag,values,k in [('target_raw',t,7),('target_corrected',corrected,0)]:
        items=[]
        for i,gsm in enumerate(IDS):
            v=[values[gsm].get(g,np.nan) for g in genes]; assert sum(np.isnan(v))==k
            items.append(a.sample(tag,k,0,gsm,labels[i],weight,v,bias,[corrected[gsm][g] for g in genes]))
        a.cohort(tag,k,0,tag,items,[0,1],list(range(2,9)),labels,env,(min(er),max(er)))
def khan(a,path):
    with path.open() as f:
        for line in f:
            r=json.loads(line); items=[]
            for i,xx in enumerate(r['x']):
                v=[None if j in r['mask'] else x for j,x in enumerate(xx)]
                items.append(a.sample('khan_'+str(r['cls']),r['k'],r['rep'],str(i+1),r['labels'][i],r['w'],v,r['bias'],xx))
                # compare the actual original JS hull endpoint, not just Python's hull implementation
                for j,key in enumerate(('lower','upper')):
                    a.rows[-1]['js_hull_'+key+'_error']=float(q(r['Z'][i][j])-items[-1][0][j])
            a.cohort('khan',r['k'],r['rep'],str(r['cls']),items,r['refs'],r['ev'],r['labels'],r['env'])
    assert len(a.rows)==9600 and len(a.cohorts)==480
def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['source','target','khan']);p.add_argument('--source',type=Path);p.add_argument('--target',type=Path);p.add_argument('--khan',type=Path);p.add_argument('--out',required=True,type=Path);o=p.parse_args()
    man=json.loads((ROOT/'data/input_manifest.json').read_text()); a=Audit()
    prov={'mode':o.mode,'python':sys.version,'numpy':np.__version__,'input_contract':'exact binary float coefficients; fixed represented source envelope; no training or measurement certification'}
    if o.mode!='khan':
        prov['source_sha256']=check(o.source,man['source']['sha256']); mf=ROOT/man['sample_manifest']['path'];prov['manifest_sha256']=check(mf,man['sample_manifest']['sha256'])
        if o.mode=='source': source(a,o.source,mf)
        else: prov['target_sha256']=check(o.target,man['target']['sha256']);target(a,o.source,o.target)
    else:
        with o.khan.open('rb') as f: prov['khan_export_sha256']=hashlib.file_digest(f,'sha256').hexdigest()
        khan(a,o.khan)
    a.write(o.out,prov)
if __name__=='__main__':main()
