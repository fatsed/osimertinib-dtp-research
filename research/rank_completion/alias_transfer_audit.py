"""Post-hoc identifier audit; no target fit, no claim of independent validation."""
import argparse,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'rank_completion'))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'shared_shift'))
from external_gate import freeze,read_target,score,digest,IDS
from rank_certificate import bounds
from fast_rank_certificate import bounds as hull
from shared_shift import checked_cutoff_interval,ba_bounds,calls
from rankcert import gap_bound
ALIASES={'CCN2':'CTGF','CRYBG1':'AIM1','ARMH4':'C14orf37','GASK1B':'FAM198B','PYM1':'WIBG','H2BC14':'HIST1H2BM','PUDP':'HDHD1'}
def run(source,target):
    m=freeze(source);t=read_target(target);raw=score(m,t);g=m['genes'];w=np.array(m['weights']);b=m['bias']
    assert not set(ALIASES.values())&set(g) and len(set(ALIASES.values()))==len(ALIASES)
    assert all(set(r['missing'])==set(ALIASES) for r in raw['rows'])
    assert all(all(a not in v and c in v for a,c in ALIASES.items()) for v in t.values())
    corrected={k:{**v,**{a:v[c] for a,c in ALIASES.items()}} for k,v in t.items()}
    fixed=score(m,corrected)
    for k in IDS:
        for v in (t[k],corrected[k]):
            x=np.array([v.get(a,np.nan) for a in g])
            assert np.allclose(bounds(w,x,b),hull(w,x,b),atol=1e-10)
    d=pd.read_csv(source,sep='\t').set_index('gene')
    a=d.loc[g,m['training_columns']].to_numpy().T
    s=rankdata(a,axis=1)@w/len(g)+b
    control=s[np.array(['_DMSO_' in c for c in m['training_columns']])]
    env=(float(control.min()),float(control.max()))
    y=np.arange(9)>=6
    def audit(r, target_values):
        z=np.array([[a['lower'],a['upper']] for a in r['rows']]);gaps=[gap_bound(w,[target_values[k].get(a,np.nan) for a in g]) for k in IDS[:2]];cut,status=checked_cutoff_interval(z[:2],env,gaps)
        result=dict(perfect_threshold_interval=[float(z[~y,1].max()),float(z[y,0].min())],ba_zero_bounds=ba_bounds(y,z,(0,0))[0],auc_bounds=[float(np.mean((z[y,0,None]>z[~y,1])+.5*(z[y,0,None]==z[~y,1]))),float(np.mean((z[y,1,None]>z[~y,0])+.5*(z[y,1,None]==z[~y,0])))],cutoff=cut,feasible=cut[0]<=cut[1],cutoff_status=status,gap_bounds=gaps)
        if result['feasible']:
            shared,independent=ba_bounds(y[2:],z[2:],cut)
            result.update(independent_ba_bounds=independent,shared_calls=calls(z[2:],cut).tolist())
            result['shared_ba_bounds' if status=='exact' else 'conservative_shared_ba_bounds']=shared
        return result
    return dict(status='retrospective_posthoc_identifier_audit_not_independent',source_sha256=digest(source),target_sha256=digest(target),model=m,aliases=ALIASES,source_control_envelope=env,reference_ids=IDS[:2],raw=raw,corrected=fixed,raw_audit=audit(raw,t),corrected_audit=audit(fixed,corrected))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('target',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    with a.output.open('x') as f:json.dump(run(a.source,a.target),f,indent=2,allow_nan=False)
