"""Real-data LOCO stress test. Same random panel masks within each held-out line.
Two lexicographically first known controls excluded from all evaluation.
Training control score envelope is empirical, not a validated transport assumption.
"""
import argparse, hashlib, itertools,json,sys
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from shared_shift import checked_cutoff_interval,ba_bounds,calls
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'base_study'))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'rank_completion'))
import washout_gate as w
from fast_rank_certificate import bounds
from rankcert import gap_bound

def test():
    rng=np.random.default_rng(42)
    for _ in range(500):
        y=np.array([1,1,0,0],bool); sets=[sorted(set(rng.integers(-3,4,3))) for i in y];a,b=sorted(rng.integers(-4,5,2)); intervals=[(min(s),max(s)) for s in sets]
        t=sorted({a,b,*[v for s in sets for v in s if a<=v<=b]}); vals=[]
        for v in itertools.product(*sets):
            for h in t: vals.append(np.mean((np.array(v)>h)==y))
        exact,outer=ba_bounds(y,intervals,(a,b));assert exact==(min(vals),max(vals)); assert outer[0]<=exact[0]<=exact[1]<=outer[1]
    return 500

def run(rna,manifest):
    X,y,g,genes,names=w.read_inputs(rna,manifest);primary=np.isin(y,w.STATES[:3]);rng=np.random.default_rng(20261128);rows=[];folds=[]
    for held in w.LINES:
        tr=(g!=held)&primary; te=(g==held)&primary
        p=w.panel(X[tr],y[tr],g[tr],'protected'); R=rankdata(X[:,p],axis=1)/len(p); sc=StandardScaler().fit(R[tr]); Z=sc.transform(R); B,H,K=w.geometry(Z[tr],y[tr],g[tr]); P=w.root_inverse(K)
        lr=LogisticRegression(C=.01,solver='liblinear',class_weight='balanced',max_iter=3000,random_state=42).fit(Z[tr]@P,y[tr]=='DTP');weight=(P@lr.coef_[0])/sc.scale_; bias=float(lr.intercept_[0]-weight@sc.mean_); clean=R@weight+bias; assert np.allclose(clean,lr.decision_function(Z@P))
        source=clean[tr&(y=='Control')]; envelope=(source.min(),source.max()); ref=np.flatnonzero(te&(y=='Control'));ref=ref[np.argsort(names[ref])][:2]; ev=np.flatnonzero(te&~np.isin(np.arange(len(y)),ref)); truth=y[ev]=='DTP'; yy=np.where(truth,1,-1)
        folds.append(dict(line=held,source_envelope=list(envelope),references=names[ref].tolist(),eval_samples=names[ev].tolist(),clean_ref=clean[ref].tolist(),clean_score=clean[ev].tolist(),clean_ba=float(balanced_accuracy_score(truth,clean[ev]>0))))
        for k in (0,7,10,20):
            for rep in range(1 if k==0 else 50):
                mask=rng.choice(len(p),k,False); V=X[np.r_[ref,ev]][:,p].copy();V[:,mask]=np.nan
                z=np.array([bounds(weight,v,bias) for v in V]); actual=clean[np.r_[ref,ev]]; assert np.all(z[:,0]<=actual+1e-8) and np.all(actual<=z[:,1]+1e-8)
                refz,z=z[:2],z[2:]; gaps=[gap_bound(weight,v) for v in V[:2]]; cut,status=checked_cutoff_interval(refz,envelope,gaps); raw=calls(z,(0,0)); row=dict(cutoff_status=status,gap_bounds=gaps,line=held,k=k,rep=rep,mask=mask.tolist(),cut=cut,feasible=cut[0]<=cut[1],raw_accepted=int(sum(raw!=0)),raw_wrong=int(sum((raw!=0)&(raw!=yy))),raw_dtp_correct=int(sum((raw==1)&truth)))
                if row['feasible']:
                    exact,outer=ba_bounds(truth,z,cut); cc=calls(z,cut); row.update(outer=outer,accepted=int(sum(cc!=0)),wrong=int(sum((cc!=0)&(cc!=yy))),dtp_correct=int(sum((cc==1)&truth)))
                    row['exact' if status=='exact' else 'conservative_shared_bounds']=exact
                    assert outer[0]<=exact[0]<=exact[1]<=outer[1]
                rows.append(row)
    return dict(status='retrospective_LOCO_common_mask_stress_not_cross_study',checks=test(),source_sha256=hashlib.sha256(rna.read_bytes()).hexdigest(),manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),folds=folds,rows=rows)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('rna',type=Path);p.add_argument('manifest',type=Path);p.add_argument('out',type=Path);a=p.parse_args();r=run(a.rna,a.manifest)
    with a.out.open('x') as f: json.dump(r,f,indent=2,allow_nan=False)
    for k in (0,7,10,20):
        a=[r for r in r['rows'] if r['k']==k];b=[r for r in a if r['cutoff_status']=='exact'];print(k,len(a),len(b),'raw accept/wrong/dtp',sum(r['raw_accepted'] for r in a),sum(r['raw_wrong'] for r in a),sum(r['raw_dtp_correct'] for r in a),'shift accept/wrong/dtp',sum(r['accepted'] for r in b),sum(r['wrong'] for r in b),sum(r['dtp_correct'] for r in b),'tight',sum(r['exact']!=r['outer'] for r in b),'mean bounds',np.mean([r['exact'] for r in b],0),np.mean([r['outer'] for r in b],0))
