"""Synthetic scalability probe. Linux, isolated workers, 3s/512MiB limits."""
import json
import random
import resource
import subprocess
import sys
import time
from fractions import Fraction as Q
from pathlib import Path
from disconnected_threshold import feasible_union, merge
from threshold_successor import Reference, cell_ba
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tests'))
from test_threshold_successor import compatible_scores


def union_ba(y,z,union):
    candidates={l for l,u in union}|{t for pair in z for t in pair if any(l<=t<=u for l,u in union)}
    if not candidates:
        return None
    p,n=sum(y),len(y)-sum(y)
    return (min(Q(sum(v==1 and l>t for v,(l,u) in zip(y,z)),2*p)+Q(sum(v==0 and u<=t for v,(l,u) in zip(y,z)),2*n) for t in candidates),max(Q(sum(v==1 and u>t for v,(l,u) in zip(y,z)),2*p)+Q(sum(v==0 and l<=t for v,(l,u) in zip(y,z)),2*n) for t in candidates))


def run(m,width,mode):
    resource.setrlimit(resource.RLIMIT_AS,(512*1024**2,512*1024**2))
    rng=random.Random(16180+m)
    w=rng.sample(range(-40,41),m+4); x=[0,0,1,2]+[None]*m
    center=(len(w)+1)*sum(w)
    y=[1,0,1,0]; z=[(center-20,center+10),(center-30,center-5),(center+5,center+30),(center-10,center+15)]
    start=time.perf_counter()
    if mode=='enumerate':
        ss=compatible_scores(w,x)
        union=merge((s-width,s) for s in set(ss))
        result=union_ba(y,z,union); extra={'completions':len(ss),'components':len(union)}
    elif mode=='gated_dp':
        ref=Reference(w,x,0,width)
        union=((ref.lo-width,ref.hi),) if ref.connected else feasible_union(w,x,0,width)
        result=union_ba(y,z,union); extra={'components':len(union),'connected_gate':ref.connected}
    elif mode=='successor':
        ref=Reference(w,x,0,width)
        result=cell_ba(y,z,[ref]); result=None if result is None else result[0]
        extra={'connected_gate':ref.connected,'search_visits':ref.visits}
    else:
        raise ValueError('invalid method')
    return {'seconds':round(time.perf_counter()-start,6),'ba':None if result is None else [str(v) for v in result],**extra}


def timed(m,width,mode):
    if m>12 and (mode=='enumerate' or (mode=='gated_dp' and width==0)):
        return {'status':'size_guard'}
    try:
        p=subprocess.run([sys.executable,__file__,'worker',str(m),str(width),mode],capture_output=True,text=True,timeout=3)
    except subprocess.TimeoutExpired:
        return {'status':'timeout','wall_limit_seconds':3}
    if p.returncode:
        return {'status':'error','returncode':p.returncode,'stderr_tail':p.stderr[-300:]}
    return {'status':'ok',**json.loads(p.stdout)}


def main(sizes):
    for m in sizes:
        for width in (0,250):
            row={'m':m,'p':m+4,'width':width,'results':{}}
            for mode in ('enumerate','gated_dp','successor'):
                row['results'][mode]=timed(m,width,mode)
            vals=[v['ba'] for v in row['results'].values() if v['status']=='ok']
            if vals and any(v!=vals[0] for v in vals):
                raise AssertionError(row)
            print(json.dumps(row),flush=True)

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='worker':
        print(json.dumps(run(int(sys.argv[2]),int(sys.argv[3]),sys.argv[4])))
    else:
        main(tuple(map(int,sys.argv[1:])) or (4,6,8,10,12,20))
