"""Exact completion-aware relative margin learning; exploratory negative gate."""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from scipy.stats import rankdata
from scipy.sparse import csr_matrix
from sklearn.metrics import balanced_accuracy_score,roc_auc_score
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'research'/'base_study'))
import washout_gate as base
class Oracle:
    def __init__(self,x,mask):
        self.p=len(x);self.m=np.array(mask,dtype=int);known=np.ones(len(x),bool);known[self.m]=False
        self.o=np.flatnonzero(known);self.o=self.o[np.argsort(x[self.o],kind='stable')]
        self.start=np.r_[0,np.flatnonzero(np.diff(x[self.o]))+1] if len(self.o) else np.array([],int)
        self.a=np.diff(np.r_[self.start,len(self.o)]);self.A=np.r_[0,np.cumsum(self.a)]
        self.base=np.repeat(self.start+(self.a+1)/2,self.a)
    def argmin(self,w):
        m=self.m[np.argsort(-w[self.m],kind='stable')];c=np.add.reduceat(w[self.o],self.start) if len(self.o) else np.array([])
        C=np.r_[0,np.cumsum(c)];slots=np.argmin(self.A[:,None]*w[m][None,:]-C[:,None],axis=0)
        assert np.all(np.diff(slots)>=0)
        r=np.empty(self.p);count=np.bincount(slots,minlength=len(self.a)+1);before=np.cumsum(count)
        r[self.o]=self.base+np.repeat(before[:-1],self.a)
        r[m]=self.A[slots]+np.arange(1,len(m)+1)
        return r/self.p
def refs(g,y,names):
    return {l:np.flatnonzero((g==l)&(y=='Control'))[np.argsort(names[(g==l)&(y=='Control')])][:2] for l in sorted(set(g))}
def fit(X,y,g,names,mode,seed=20261128):
    n,p=X.shape;rr=refs(g,y,names);use=np.setdiff1d(np.arange(n),np.concatenate(list(rr.values())))
    yy=np.where(y[use]=='DTP',1.,-1.);N=len(use);rng=np.random.default_rng(seed)
    masks=[np.array([],int)]+[rng.choice(p,7,False) for _ in range(8)]
    O=[[Oracle(x,m) for x in X] for m in masks] if mode=='robust' else []
    R=rankdata(X,axis=1)/p
    clean=np.array([R[i]-R[rr[g[i]]].mean(0) for i in use]);weight=np.where(yy>0,.5/sum(yy>0),.5/sum(yy<0));obj=np.r_[np.zeros(p+1),.05*np.ones(p),weight]
    cuts=[(j,yy[j]*clean[j]) for j in range(N)]
    if mode=='augment':
        for m in masks[1:]:
            z=R.copy();keep=np.setdiff1d(np.arange(p),m);z[:,keep]=rankdata(X[:,keep],axis=1)/len(keep);z[:,m]=.5
            cuts.extend((j,yy[j]*(z[i]-z[rr[g[i]]].mean(0))) for j,i in enumerate(use))
    for it in range(100):
        A=np.zeros((2*p+len(cuts),2*p+1+N));rhs=np.r_[np.zeros(2*p),-np.ones(len(cuts))]
        ix=np.arange(p);A[ix,ix]=1;A[ix,p+1+ix]=-1;A[p+ix,ix]=-1;A[p+ix,p+1+ix]=-1
        for k,(j,v) in enumerate(cuts,2*p):
            A[k,:p]=-v;A[k,p]=yy[j];A[k,2*p+1+j]=-1
        sol=linprog(obj,A_ub=csr_matrix(A),b_ub=rhs,bounds=[(None,None)]*(p+1)+[(0,None)]*(p+N),method='highs')
        assert sol.success,sol.message
        w=sol.x[:p];t=sol.x[p];slack=sol.x[2*p+1:];new=[];maxviol=0.
        if mode=='robust':
            for o in O:
                pos=np.array([v.argmin(w) for v in o]);neg=np.array([v.argmin(-w) for v in o])
                for j,i in enumerate(use):
                    a,b=(pos,neg) if yy[j]>0 else (neg,pos)
                    v=yy[j]*(a[i]-b[rr[g[i]]].mean(0));vi=1-v@w+yy[j]*t-slack[j];maxviol=max(maxviol,vi)
                    if vi>1e-7:new.append((j,v))
        if not new:return w,t,dict(iterations=it+1,cuts=len(cuts),objective=float(sol.fun),max_violation=float(maxviol),gap_upper=float(maxviol),nnz=int(sum(abs(w)>1e-8)))
        cuts.extend(new)
    raise RuntimeError('no convergence')
def evaluate(X,y,g,names,w,t,seed=20261129):
    rr=refs(g,y,names);assert len(rr)==1;ref=next(iter(rr.values()));ev=np.setdiff1d(np.arange(len(y)),ref);truth=y[ev]=='DTP';R=rankdata(X,axis=1)/len(w);score=(R[ev]-R[ref].mean(0))@w-t
    out=dict(ba=float(balanced_accuracy_score(truth,score>0)),auc=float(roc_auc_score(truth,score)),dtp=int(sum((score>0)&truth)),rows=[dict(id=names[i],state=y[i],score=float(s)) for i,s in zip(ev,score)],mask=[])
    rng=np.random.default_rng(seed)
    for k in (7,10,20):
        accepted=wrong=dtp=0
        for _ in range(50):
            m=rng.choice(len(w),k,False);o=[Oracle(x,m) for x in X];lo=np.array([a.argmin(w)@w for a in o]);hi=np.array([a.argmin(-w)@w for a in o]);L=lo[ev]-hi[ref].mean()-t;U=hi[ev]-lo[ref].mean()-t
            assert np.all(L<=score+1e-7) and np.all(U>=score-1e-7)
            c=np.where(L>1e-9,1,np.where(U< -1e-9,-1,0));accepted+=sum(c!=0);wrong+=sum((c!=0)&(c!=np.where(truth,1,-1)));dtp+=sum((c==1)&truth)
        out['mask'].append(dict(k=k,n=50*len(ev),accepted=int(accepted),wrong=int(wrong),dtp=int(dtp)))
    return out
def inputs(rna,manifest):
    X,y,g,genes,names=base.read_inputs(rna,manifest);primary=np.isin(y,base.STATES[:3])
    return X[primary],y[primary],g[primary],genes,names[primary]
def main():
    p=argparse.ArgumentParser();p.add_argument('rna',type=Path);p.add_argument('manifest',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
    X,y,g,genes,names=inputs(a.rna,a.manifest);out=[]
    for held in base.LINES:
        tr=g!=held;te=~tr;panel=base.panel(X[tr],y[tr],g[tr],'protected')
        for mode in ('clean','augment','robust'):
            w,t,d=fit(X[tr][:,panel],y[tr],g[tr],names[tr],mode)
            out.append(dict(held=held,mode=mode,diag=d,**evaluate(X[te][:,panel],y[te],g[te],names[te],w,t)))
    with a.out.open('x') as f:json.dump(out,f,indent=2)
if __name__=='__main__':main()
