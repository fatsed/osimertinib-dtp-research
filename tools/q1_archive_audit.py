"""Post-hoc descriptive audit of frozen MILE archives, excluding references from evaluation."""
import argparse,csv,gzip,io,json,zipfile
from collections import defaultdict,Counter
from fractions import Fraction as F
from pathlib import Path
from statistics import mean,median

def require(ok,msg):
    if not ok: raise ValueError(msg)

def decision(lo,hi,a=0,b=0):
    return 1 if lo>b else -1 if hi<=a else 0

def ba_at(rows,t):
    p=sum(y for y,l,u in rows);n=len(rows)-p
    return (F(sum(y and l>t for y,l,u in rows),2*p)+F(sum(not y and u<=t for y,l,u in rows),2*n), F(sum(y and u>t for y,l,u in rows),2*p)+F(sum(not y and l<=t for y,l,u in rows),2*n))

def ba_shared(rows,a,b):
    # Initialize at left boundary; then process all events strictly inside/at right boundary.
    p=sum(y for y,l,u in rows);n=len(rows)-p
    lo,hi=ba_at(rows,a);mn,mx=lo,hi;events=defaultdict(lambda:[0,0])
    for y,l,u in rows:
        if y: events[l][0]-=n;events[u][1]-=n
        else: events[u][0]+=p;events[l][1]+=p
    for t,(dl,dh) in sorted(events.items()):
        if a<t<=b:
            lo+=F(dl,2*p*n);hi+=F(dh,2*p*n);mn=min(mn,lo);mx=max(mx,hi)
    return mn,mx

def audit(d):
    with zipfile.ZipFile(next(d.glob('*-mile-frozen-models.zip'))) as z:
        models={m['model']:m for m in json.loads(z.read('models.json'))['models'] if m['universe']=='common'}
    with zipfile.ZipFile(next(d.glob('*-mile-mapping-*.zip'))) as z:
        roles={r['gsm']:r['role'] for r in csv.DictReader(io.StringIO(z.read('sample_roles.csv').decode())) if r['role'].startswith('target_')}
    require(Counter(roles.values())=={'target_reference':2,'target_evaluation':672},'roles')
    profiles={}; strata=defaultdict(Counter); summary=Counter(); widths=[]; shared_coverage=[]; bymodel=defaultdict(list)
    paths=sorted(p for p in list(d.glob('*-mile-masks-*.zip'))+list(d.glob('*-mile-pathway-*.zip')) if '-plan.zip' not in p.name)
    require(len(paths)==6,'archive count')
    for path in paths:
        with zipfile.ZipFile(path) as z:
            scenarios=json.loads(z.read('scenarios.json'));meta=json.loads(z.read('summary.json'));model=meta['model'];den=int(meta['denominator']);a0,b0=[F(v)*den for v in models[model]['source_calibration_negative_envelope']];require(a0.denominator==b0.denominator==1,'scale')
            data=defaultdict(dict)
            with gzip.GzipFile(fileobj=z.open('score_cases.csv.gz')) as f:
                for r in csv.DictReader(io.TextIOWrapper(f,encoding='utf-8')):
                    key=(r['family'],int(r['k']),int(r['rep']));gsm=r['gsm'];require(gsm not in data[key] and roles[gsm]==r['role'],'identity/role');data[key][gsm]=(int(r['label']),*[int(r[k]) for k in ('lower_numerator','upper_numerator','box_lower_numerator','box_upper_numerator','clean_numerator')])
            require(len(data)==len(scenarios),'scenario count')
            for s in scenarios:
                key=(s['family'],s['k'],s['rep']);items=data.pop(key);require(items.keys()==roles.keys(),'profile set');refs=[v for g,v in items.items() if roles[g]=='target_reference'];ev={g:v for g,v in items.items() if roles[g]=='target_evaluation'};a=max(v[1]-b0 for v in refs);b=min(v[2]-a0 for v in refs);require(a<=b and s['shared_status']=='exact','nonexact or empty scenario');rows=[v[:3] for v in ev.values()];lo,hi=ba_shared(rows,a,b)
                p=sum(v[0] for v in rows);n=len(rows)-p
                ind=(F(sum(y and l>b for y,l,u in rows),2*p)+F(sum(not y and u<=a for y,l,u in rows),2*n),F(sum(y and u>a for y,l,u in rows),2*p)+F(sum(not y and l<=b for y,l,u in rows),2*n))
                require((lo,hi)==tuple(map(F,s['shared']['ba'])) and ind==tuple(map(F,s['shared']['independent_ba'])),'BA discrepancy');gain=(ind[1]-ind[0])-(hi-lo);require(gain>=0,'width');widths.append(float(gain));bymodel[model].append(float(gain));summary['scenarios']+=1;summary['strict_shared_tightening']+=gain>0
                shared_n=shared_wrong=0
                for gsm,(y,l,u,bl,bu,clean) in ev.items():
                    ex,box,sh=decision(l,u),decision(bl,bu),decision(l,u,a,b);truth=1 if y else -1;require(not box or ex==box,'box nesting');require(not ex or ex==decision(clean,clean),'flip');shared_n+=bool(sh);shared_wrong+=bool(sh and sh!=truth)
                    c=Counter(n=1,exact=bool(ex),box=bool(box),exact_wrong=bool(ex and ex!=truth),box_wrong=bool(box and box!=truth),extra=bool(ex and not box));summary.update(c);strata[(model,s['family'],s['k'],y)].update(c)
                    if gsm not in profiles:profiles[gsm]=(y,Counter())
                    require(profiles[gsm][0]==y,'label changes');profiles[gsm][1].update(c)
                require(shared_n==s['shared']['metrics']['accepted'] and shared_wrong==s['shared']['metrics']['wrong'],'shared calls');shared_coverage.append(shared_n/len(ev));summary['shared_accepted']+=shared_n;summary['shared_wrong']+=shared_wrong
    require(len(profiles)==672 and all(c['n']==1620 for y,c in profiles.values()),'profile denominator')
    gains=[c['extra']/c['n'] for y,c in profiles.values()]
    def group(values):return dict(n=len(values),mean=mean(values),median=median(values),minimum=min(values),maximum=max(values))
    return dict(scope='post-hoc descriptive fixed cohort; no iid or population inference; shared BA checked from stored endpoints conditional on archived exact status, not an independent gap/score solver proof',counts=dict(summary),profile_gain=group(gains),profiles_with_gain=sum(g>0 for g in gains),class_profile_gain={str(y):group([c['extra']/c['n'] for t,c in profiles.values() if t==y]) for y in (0,1)},shared_width_reduction=group(widths),shared_width_by_model={m:group(v) for m,v in bymodel.items()},shared_coverage=group(shared_coverage),strata=[dict(model=m,family=f,k=k,label=y,**c) for (m,f,k,y),c in sorted(strata.items())])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();result=audit(a.directory)
    with a.out.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps({k:v for k,v in result.items() if k!='strata'},indent=2))
