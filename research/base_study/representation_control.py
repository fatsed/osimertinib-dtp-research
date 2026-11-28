"""Post-hoc matched representation audit, not a selection protocol."""
import argparse
import numpy as np
from pathlib import Path
from scipy.stats import rankdata
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score,roc_auc_score
import washout_gate as w

def run(rna,manifest):
    X,y,g,genes,names=w.read_inputs(rna,manifest)
    primary=np.isin(y,w.STATES[:3])
    for selector in ['base_ols','dual_plain']:
        for representation in ['raw','rank']:
            yy=[];ss=[];aa=[]
            for held in w.LINES:
                tr=(g!=held)&primary;te=(g==held)&primary
                p=w.panel(X[tr],y[tr],g[tr],selector)
                R=X[:,p] if representation=='raw' else rankdata(X[:,p],axis=1)/len(p)
                sc=StandardScaler().fit(R[tr]);Z=sc.transform(R)
                clf=LogisticRegression(C=.01,solver='liblinear',class_weight='balanced',max_iter=3000,random_state=42).fit(Z[tr],y[tr]=='DTP')
                s=clf.decision_function(Z[te]);t=y[te]=='DTP'
                yy.extend(t);ss.extend(s);aa.append(roc_auc_score(t,s))
            print(selector,representation,balanced_accuracy_score(yy,np.array(ss)>0),np.mean(aa),sum(np.array(yy)&(np.array(ss)>0)))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('rna',type=Path);p.add_argument('manifest',type=Path);a=p.parse_args();run(a.rna,a.manifest)
