"""Exploratory Watermelon observed-label audit (not biological ground truth).
Usage: python lineage_audit.py METADATA.tsv.gz OUTPUT.json
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, cohen_kappa_score

def run(path):
    m = pd.read_csv(path, sep="\t")
    assert m.index.is_unique
    z = m.dropna(subset=["lineage_barcode"])
    a = pd.crosstab(z.lineage_barcode, z.sample_name)
    def endpoint(rep):
        x = a[[f"14_rep{rep}_{s}" for s in ("low","med","high")]].to_numpy()
        n = x.sum(1)
        margin = 2*x-n[:,None]
        y = np.where(margin[:,0]>0,1,np.where(margin[:,2]>0,-1,0))
        return pd.DataFrame({"n":n,"y":y,"margin":np.maximum(margin[:,0],margin[:,2])},index=a.index)
    e1,e2=endpoint(1),endpoint(2)
    shared=(e1.n>0)&(e2.n>0)
    report={"status":"exploratory_observed_sorted_gate_counts_not_population_fate",
            "source_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
            "cells":len(m),"barcoded_cells":len(z),"unique_lineages":len(a),
            "shared_endpoint_lineages":int(shared.sum()),"agreement":[],"baseline":[]}
    for d in (0,1,2,3):
        k=shared&(e1.margin>d)&(e2.margin>d)
        report["agreement"].append(dict(deletions=d,n=int(k.sum()),agree=int((e1.y[k]==e2.y[k]).sum()),
          cycling_rep1=int((e1.y[k]==1).sum()),cycling_rep2=int((e2.y[k]==1).sum()),
          kappa=float(cohen_kappa_score(e1.y[k],e2.y[k])) if k.any() else None))
    report["size_control"]=[]
    for n in (1,2,3,4,5):
        k=shared&(e1.margin>0)&(e2.margin>0)&(e1.n>=n)&(e2.n>=n)
        report["size_control"].append(dict(min_cells=n,n=int(k.sum()),agree=int((e1.y[k]==e2.y[k]).sum())))
    folds=np.array([int(hashlib.sha256(s.encode()).hexdigest()[:8],16)%5 for s in a.index])
    for day in (3,7):
        for d in (0,1):
            for train,test in ((1,2),(2,1)):
                e,et=(e1,e2) if train==1 else (e2,e1)
                c,ct=a[f"{day}_rep{train}"],a[f"{day}_rep{test}"]
                k,kt=(c>0)&(e.margin>d),(ct>0)&(et.margin>d)
                yy,ss=[],[]
                for fold in range(5):
                    tr,te=k&(folds!=fold),kt&(folds==fold)
                    assert not set(a.index[tr])&set(a.index[te])
                    model=LogisticRegression(class_weight="balanced").fit(np.log1p(c[tr].to_numpy())[:,None],e.y[tr])
                    ss.extend(model.decision_function(np.log1p(ct[te].to_numpy())[:,None]))
                    yy.extend(et.y[te])
                report["baseline"].append(dict(day=day,deletions=d,train_rep=train,test_rep=test,n=len(yy),
                    cycling=int(np.sum(np.array(yy)==1)),auc=float(roc_auc_score(yy,ss)),
                    ba=float(balanced_accuracy_score(yy,np.where(np.array(ss)>0,1,-1)))))
    return report

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("metadata",type=Path);p.add_argument("output",type=Path)
    args=p.parse_args()
    with args.output.open("x") as f:
        json.dump(run(args.metadata),f,indent=2,allow_nan=False)
