"""Post-hoc frozen MILE reference sensitivity; no fitting or score-based selection."""
import argparse,csv,gzip,hashlib,io,json,zipfile
from bisect import bisect_right
from collections import Counter,defaultdict
from fractions import Fraction as F
from pathlib import Path

def require(x,msg):
    if not x: raise ValueError(msg)

def key(s): return hashlib.sha256(s.encode()).hexdigest()

def gap_bound(w,mask):
    # Max over ANY subset of known weights, hence all possible observed tie blocks.
    miss=[w[i] for i in mask];known=[v for i,v in enumerate(w) if i not in mask]
    g=max(miss)-min(miss)
    for t in (min(miss),max(miss)):
        d=[t-v for v in known]
        g=max(g,sum(max(x,0) for x in d),-sum(min(x,0) for x in d))
    return g

def evaluate(d):
    with zipfile.ZipFile(next(d.glob('*-mile-mapping-*.zip'))) as z:
        roles={r['gsm']:(r['role'],int(r['lineage']=='AML')) for r in csv.DictReader(io.StringIO(z.read('sample_roles.csv').decode())) if r['role'].startswith('target_')}
    orig=sorted(g for g,(role,y) in roles.items() if role=='target_reference');neg=[g for g,(role,y) in roles.items() if role=='target_evaluation' and y==0]
    require(len(orig)==2 and len(neg)==428 and all(roles[g][1]==0 for g in orig),'role counts')
    pool=sorted(neg,key=lambda g:key('rankcert-pool-v1|'+g))[:32]
    hold=sorted(g for g,(role,y) in roles.items() if role=='target_evaluation' and g not in pool)
    require(len(hold)==640,'holdout')
    choices=[('original2',orig)]
    for seed in range(8):
        order=sorted(pool,key=lambda g:key(f'rankcert-order-v1|{seed}|'+g))
        choices.extend((str(n),order[:n]) for n in (1,2,4,8,16))
    choices.append(('32',pool))
    with zipfile.ZipFile(next(d.glob('*-mile-frozen-models.zip'))) as z:
        models={m['model']:m for m in json.loads(z.read('models.json'))['models'] if m['universe']=='common'}
    paths=sorted(p for p in list(d.glob('*-mile-masks-*.zip'))+list(d.glob('*-mile-pathway-*.zip')) if '-plan.zip' not in p.name)
    require(len(paths)==6,'archives')
    total=defaultdict(Counter);strata=defaultdict(Counter);scenarios=0
    for path in paths:
        with zipfile.ZipFile(path) as z:
            meta=json.loads(z.read('summary.json'));model=meta['model'];m=models[model];den=int(meta['denominator']);w=[int(F(v)*den/(2*len(m['weights']))) for v in m['weights']];require(all(F(v)*den/(2*len(w))==u for v,u in zip(m['weights'],w)),'weight scale');a0,b0=[F(v)*den for v in m['source_calibration_negative_envelope']];require(a0.denominator==b0.denominator==1,'envelope scale');a0,b0=int(a0),int(b0)
            data=defaultdict(dict)
            with gzip.GzipFile(fileobj=z.open('score_cases.csv.gz')) as f:
                for r in csv.DictReader(io.TextIOWrapper(f,encoding='utf-8')):
                    k=(r['family'],int(r['k']),int(r['rep']));g=r['gsm'];require(g not in data[k] and roles[g]==(r['role'],int(r['label'])),'identity');data[k][g]=tuple(int(r[c]) for c in ('lower_numerator','upper_numerator','clean_numerator'))
            for s in json.loads(z.read('scenarios.json')):
                items=data.pop((s['family'],s['k'],s['rep']));require(items.keys()==roles.keys(),'profile set');scenarios+=1
                pos=[items[g] for g in hold if roles[g][1]];neg=[items[g] for g in hold if not roles[g][1]];p,n=len(pos),len(neg);require((p,n)==(244,396),'class counts')
                pl,pu,nl,nu=[sorted(v[i] for v in group) for group,i in ((pos,0),(pos,1),(neg,0),(neg,1))]
                events=sorted(set(pl+pu+nl+nu));low=[p*n];high=[p*n]
                for t in events:
                    low.append((p-bisect_right(pl,t))*n+bisect_right(nu,t)*p)
                    high.append((p-bisect_right(pu,t))*n+bisect_right(nl,t)*p)
                universal=gap_bound(w,s['mask'])<=b0-a0
                for label,refs in choices:
                    a=max(items[g][0]-b0 for g in refs);b=min(items[g][1]-a0 for g in refs)
                    witness=max(items[g][2]-b0 for g in refs)<=min(items[g][2]-a0 for g in refs)
                    c=Counter(trials=1,empty=int(a>b),clean_witness=int(witness),universal_pass=int(universal))
                    if a<=b:
                        exact=universal or (label=='original2' and s['shared_status']=='exact');c['exact']+=int(exact);c['outer_only']+=int(not exact);c['nonempty']+=1
                        ia,ib=bisect_right(events,a),bisect_right(events,b);mn=min(low[ia:ib+1]);mx=max(high[ia:ib+1]);indlo=(p-bisect_right(pl,b))*n+bisect_right(nu,a)*p;indhi=(p-bisect_right(pu,a))*n+bisect_right(nl,b)*p;require(indlo<=mn<=mx<=indhi,'BA bounds')
                        c['ba_width_num']+=mx-mn;c['ind_width_num']+=indhi-indlo;c['strict_outer_tightening']+=int(mx-mn<indhi-indlo)
                        accepted=p-bisect_right(pl,b)+bisect_right(pu,a)+n-bisect_right(nl,b)+bisect_right(nu,a);wrong=bisect_right(pu,a)+n-bisect_right(nl,b);c['accepted']+=accepted;c['wrong']+=wrong;c['evaluation_cases']+=p+n
                    else: require(not witness,'empty with clean witness')
                    total[label].update(c);strata[(label,model,s['family'],s['k'])].update(c)
            require(not data,'unmatched cases')
    require(scenarios==1620,'scenario total')
    def report(c):
        d=dict(c);q=c['nonempty'];d.update(coverage=c['accepted']/c['evaluation_cases'] if q else None,mean_outer_ba_width=c['ba_width_num']/(2*244*396*q) if q else None,mean_independent_ba_width=c['ind_width_num']/(2*244*396*q) if q else None);return d
    return dict(scope='post-hoc frozen archive; fixed holdout; outer-only bounds conservative, not exact feasibility; clean witness diagnostic only; no iid inference',scenarios=scenarios,holdout={'negative':396,'positive':244},pool_size=32,selection_hash=key('\n'.join(sorted(pool))),results={k:report(v) for k,v in total.items()},strata=[dict(size=k[0],model=k[1],family=k[2],k=k[3],**report(v)) for k,v in sorted(strata.items())])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();r=evaluate(a.directory)
    with a.out.open('x') as f:json.dump(r,f,indent=2);f.write('\n')
    print(json.dumps({k:v for k,v in r.items() if k!='strata'},indent=2))
