"""Linux per-call VmHWM reset audit. Workers launched directly from shell, not a large parent."""
import argparse,gc,json,os,platform,statistics,sys
from pathlib import Path
from scalability import PS,RATES,CAP,METHODS,case,args_for,require

def status():
    out={}
    with open('/proc/self/status') as f:
        for line in f:
            if line.startswith(('VmRSS:','VmHWM:')):
                k,v=line.split(':',1);n,u=v.split()
                require(u=='kB','unexpected procfs units')
                out[k]=int(n)*1024
    require(set(out)=={'VmRSS','VmHWM'},'missing procfs memory counters')
    return out

def reset():
    gc.collect()
    previous=status()
    with open('/proc/self/clear_refs','w') as f:f.write('5\n')
    baseline=status()
    # Linux counters are page-granular and may be batched.
    require(baseline['VmHWM']>=baseline['VmRSS'],'invalid post-reset counters')
    return previous,baseline

def self_test():
    old,b=reset()
    a=bytearray(32*1024**2)
    for i in range(0,len(a),4096):a[i]=1
    h=status()
    require(h['VmHWM']-b['VmHWM']>=16*1024**2,'peak counter failed allocation control')
    del a;gc.collect()
    before,after=reset()
    require(after['VmHWM']<before['VmHWM'],'clear_refs reset failed allocation control')
    print(json.dumps(dict(status='rss_control_passed',baseline=b,allocation_peak=h,before_second_reset=before,after_second_reset=after)))

def worker(a):
    w,x,b=case(a.p,a.rate,a.tied,0);fn=METHODS[a.method];args=args_for(a.method,w,x,b)
    prior,baseline=reset()
    result=fn(*args)
    end=status()
    require(result[0]<=result[1],'invalid score interval')
    require(end['VmHWM']>=baseline['VmHWM'],'unexpected decreasing peak')
    print(json.dumps(dict(p=a.p,rate=a.rate,tied=a.tied,method=a.method,prior_rss=prior['VmRSS'],prior_hwm=prior['VmHWM'],
        baseline_rss=baseline['VmRSS'],baseline_hwm=baseline['VmHWM'],end_rss=end['VmRSS'],peak_rss=end['VmHWM'],
        peak_above_reset=end['VmHWM']-baseline['VmHWM'],peak_above_baseline_rss=end['VmHWM']-baseline['VmRSS'],
        pid=os.getpid())))

def summary(a):
    rows=[json.loads(l) for l in a.rows.read_text().splitlines()]
    expected={(p,r,t,m) for p in PS for r in RATES for t in (0,1) for m in METHODS if p<=CAP.get(m,10000)}
    actual={(v['p'],v['rate'],v['tied'],v['method']) for v in rows}
    require(expected==actual and len(rows)==len(expected),'missing or duplicate cases')
    control=json.loads(a.control.read_text());require(control['status']=='rss_control_passed','control failure')
    ag=[]
    for p in PS:
        for m in METHODS:
            v=[r for r in rows if r['p']==p and r['method']==m]
            if not v:continue
            ag.append(dict(p=p,method=m,n=len(v),max_peak_rss=max(x['peak_rss'] for x in v),
                median_baseline_rss=statistics.median(x['baseline_rss'] for x in v),
                max_peak_above_reset=max(x['peak_above_reset'] for x in v),
                median_peak_above_reset=statistics.median(x['peak_above_reset'] for x in v),
                positive_increments=sum(x['peak_above_reset']>0 for x in v)))
    report=dict(status='rss_reset_audit_complete',cases=len(rows),control=control,platform=platform.platform(),aggregate=ag,
        limitations=['Linux procfs VmHWM reset after imports and input construction, one uninstrumented call per cell',
        'resident pages and allocator reuse, coarse counters; zero incremental RSS is not zero allocations',
        'absolute RSS includes runtime and prepared inputs; no cross-machine or algorithmic lower bound claim',
        'DP/box caps unchanged; synthetic inputs identical to original first cases'])
    with a.out.open('x') as f:json.dump(report,f,indent=2);f.write('\n')
    print(json.dumps(report))

def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['control','worker','summary']);p.add_argument('--p',type=int);p.add_argument('--rate',type=int);p.add_argument('--tied',type=int);p.add_argument('--method',choices=METHODS);p.add_argument('--rows',type=Path);p.add_argument('--control',type=Path);p.add_argument('--out',type=Path);a=p.parse_args()
    if a.mode=='control':self_test()
    elif a.mode=='worker':worker(a)
    else:summary(a)
if __name__=='__main__':main()
