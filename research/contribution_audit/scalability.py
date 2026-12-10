"""Synthetic scaling benchmark of existing implementations; not biological evidence."""
import argparse,csv,gc,json,math,os,platform,resource,statistics,subprocess,sys,time,tracemalloc
from fractions import Fraction as Q
from pathlib import Path
import numpy as np
from rankcert.rational import rank_bounds,balanced_accuracy_bounds
from rankcert.rank_completion import bounds as hull
from rankcert.classical import chain_bounds
from rankcert.reference import bounds as dp,box

SEED=20261128
PS=(100,250,500,1000,2000,5000,10000)
RATES=(10,30,55)
METHODS={'hull':hull,'chain':chain_bounds,'dp':dp,'box':box,'rational':rank_bounds}
CAP={'dp':1000,'box':2000}
def require(c,msg):
    if not c:raise ValueError(msg)
def case(p,rate,tied,rep):
    rng=np.random.default_rng(np.random.SeedSequence([SEED,p,rate,tied,rep]))
    w=rng.normal(size=p)/math.sqrt(p);x=rng.normal(size=p)
    if tied:x=np.round(x,1)
    x[rng.choice(p,p*rate//100,replace=False)]=np.nan
    return w,x,0.125
def lower2(blocks,missing):
    stack=[]
    for i,(a,c) in enumerate(blocks):
        stack.append((i,i+1,a,c))
        while len(stack)>1 and stack[-2][3]*stack[-1][2]<stack[-1][3]*stack[-2][2]:
            j,k,u,v=stack.pop();h,_,p,q=stack.pop();stack.append((h,k,p+u,q+v))
    pos=j=val=0
    for h,k,p,q in stack:
        while j<len(missing) and missing[j]*p>=q:
            pos+=1;val+=2*pos*missing[j];j+=1
        for a,c in blocks[h:k]:
            val+=c*(2*pos+a+1);pos+=a
    for t in missing[j:]:
        pos+=1;val+=2*pos*t
    return val
def integer_bounds(w,x,b):
    f=[Q(float(v)) for v in w]+[Q(float(b))]
    D=math.lcm(*(v.denominator for v in f));ints=[int(v*D) for v in f]
    groups={};miss=[]
    for v,t in zip(x,ints[:-1]):
        if np.isnan(v):miss.append(t)
        else:
            a,c=groups.get(float(v),(0,0));groups[float(v)]=(a+1,c+t)
    blocks=[groups[v] for v in sorted(groups)]
    z=ints[-1]*2*len(w);den=2*len(w)*D
    return Q(z+lower2(blocks,sorted(miss,reverse=True)),den),Q(z-lower2([(a,-c) for a,c in blocks],sorted([-v for v in miss],reverse=True)),den)
METHODS['integer']=integer_bounds
def args_for(m,w,x,b):
    return (w.tolist(),x.tolist(),b) if m=='rational' else (w,x,b)
def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
def memory(a):
    w,x,b=case(a.p,a.rate,a.tied,0);fn=METHODS[a.method];args=args_for(a.method,w,x,b)
    gc.collect();before=rss();fn(*args);after=rss()
    tracemalloc.start()
    try:fn(*args);peak=tracemalloc.get_traced_memory()[1]
    finally:tracemalloc.stop()
    print(json.dumps(dict(rss_peak_bytes=after,rss_highwater_increase_bytes=max(0,after-before),tracemalloc_peak_bytes=peak)))
def decision(z):return 1 if z[0]>0 else -1 if z[1]<=0 else 0
def error(z,e):
    z=tuple(Q(float(t)) for t in z)
    return float(max(abs(z[0]-e[0]),abs(z[1]-e[1]))),int(z[0]>e[0]),int(z[1]<e[1]),int(decision(z)!=decision(e))
def run(a):
    a.out.mkdir(parents=True,exist_ok=False);rows=[]
    for p in PS:
        for rate in RATES:
            for tied in (0,1):
                for rep in range(5):
                    w,x,b=case(p,rate,tied,rep);e=rank_bounds(w.tolist(),x.tolist(),b)
                    for m,fn in METHODS.items():
                        if p>CAP.get(m,10000):continue
                        args=args_for(m,w,x,b)
                        z=fn(*args)
                        if m in ('rational','integer'):
                            require(z==e,'exact solver mismatch');er=il=iu=flip=0
                        elif m=='box':
                            require(float(z[0])<=float(e[0])+1e-9 and float(z[1])>=float(e[1])-1e-9,'float box containment beyond tolerance');er=il=iu=flip=None
                        else:
                            er,il,iu,flip=error(z,e)
                        # Input conversion excluded equally: already prepared public API arguments.
                        ts=[]
                        for _ in range(3):
                            t=time.perf_counter_ns();fn(*args);ts.append(time.perf_counter_ns()-t)
                        row=dict(p=p,rate=rate,tied=tied,rep=rep,method=m,k=int(np.isnan(x).sum()),observed_blocks=len(np.unique(x[np.isfinite(x)])),median_ns=statistics.median(ts),width=float(z[1]-z[0]),max_abs_error=er,inward_lower=il,inward_upper=iu,strict_flip=flip)
                        if rep==0:
                            cmd=[sys.executable,__file__,'memory','--p',str(p),'--rate',str(rate),'--tied',str(tied),'--method',m]
                            row.update(json.loads(subprocess.check_output(cmd,text=True)))
                        rows.append(row)
                print(f'completed p={p} missing={rate}% ties={tied}',flush=True)
    fields=sorted(set().union(*(r.keys() for r in rows)))
    with (a.out/'cases.csv').open('x',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=fields);wr.writeheader();wr.writerows(rows)
    ag=[]
    for p in PS:
        for m in METHODS:
            v=[r for r in rows if r['p']==p and r['method']==m]
            if not v:continue
            ag.append(dict(p=p,method=m,n=len(v),median_ms=statistics.median(r['median_ns'] for r in v)/1e6,
                max_tracemalloc_bytes=max(r['tracemalloc_peak_bytes'] for r in v if 'tracemalloc_peak_bytes' in r),
                max_rss_bytes=max(r['rss_peak_bytes'] for r in v if 'rss_peak_bytes' in r),
                max_rss_highwater_increase_bytes=max(r['rss_highwater_increase_bytes'] for r in v if 'rss_highwater_increase_bytes' in r),
                max_abs_error=max((r['max_abs_error'] for r in v if r['max_abs_error'] is not None),default=None),
                inward_lower=sum(r['inward_lower'] or 0 for r in v),inward_upper=sum(r['inward_upper'] or 0 for r in v),strict_flip=sum(r['strict_flip'] or 0 for r in v)))
    report=dict(status='synthetic_scalability_complete',seed=SEED,python=sys.version,numpy=np.__version__,platform=platform.platform(),cpu_count=os.cpu_count(),cases=len(rows),aggregate=ag,
        caps=CAP,limitations=['synthetic generated vectors, not biological data','float algorithms not certified machine bounds','memory fresh child peak RSS includes interpreter and inputs; high-water increase may be zero','tracemalloc separate instrumented call; not timing','DP and box capped by protocol, not observed failures','integer implementation research-only, not independent scheduling algorithm'])
    (a.out/'summary.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['run','memory']);p.add_argument('--out',type=Path);p.add_argument('--p',type=int);p.add_argument('--rate',type=int);p.add_argument('--tied',type=int);p.add_argument('--method',choices=METHODS);a=p.parse_args()
    if a.mode=='memory':memory(a)
    else:run(a)
if __name__=='__main__':main()
