"""Reactome membership-only mask planning, before masked target evaluation."""
import argparse,hashlib,json,urllib.request
from collections import defaultdict
from pathlib import Path
import numpy as np
import mile_masks as mm
from mile_affine import require,write_json,sha
URL='https://reactome.org/download/current/NCBI2Reactome_All_Levels.txt'
VERSION='https://reactome.org/ContentService/data/database/version'
def version():
    with urllib.request.urlopen(VERSION,timeout=60) as f:return f.read().decode().strip()
def plan(a):
    models,_,_=mm.load(a);panel=models[0]['panel'];ix={str(p['entrez']):i for i,p in enumerate(panel)}
    v=version();require(v.isdigit(),'invalid Reactome version')
    pathways=defaultdict(set);names={};h=hashlib.sha256()
    with urllib.request.urlopen(URL,timeout=180) as f:
        for line in f:
            h.update(line);parts=line.decode().rstrip('\r\n').split('\t')
            require(len(parts)==6,'unexpected Reactome column count')
            gene,pid,link,name,evidence,species=parts
            if species=='Homo sapiens' and pid.startswith('R-HSA-') and gene in ix:
                pathways[pid].add(ix[gene]);names[pid]=name
    require(version()==v,'release changed during download')
    eligible={k:sorted(p for p,g in pathways.items() if len(g)>=k) for k in mm.KS}
    levels=[k for k in mm.KS if eligible[k]]
    require(bool(levels),'no eligible pathways for specified levels')
    rows=[]
    for k in levels:
        for rep in range(30):
            rng=np.random.default_rng(np.random.SeedSequence([mm.SEED,4,k,rep]))
            p=eligible[k][int(rng.integers(len(eligible[k])))]
            mask=sorted(rng.choice(sorted(pathways[p]),k,replace=False).tolist())
            for m in models:rows.append(dict(model=m['model'],family='pathway',k=k,rep=rep,mask=mask,pathway_id=p))
    a.out.mkdir(parents=True,exist_ok=False)
    obj=dict(status='reactome_pathway_plan',models_sha256=mm.MODEL_SHA,release=v,source_url=URL,source_sha256=h.hexdigest(),
        eligible_counts={str(k):len(p) for k,p in eligible.items()},levels=levels,skipped_levels=[k for k in mm.KS if k not in levels],
        pathways=[dict(id=p,name=names[p],indices=sorted(g)) for p,g in sorted(pathways.items())],rows=rows)
    write_json(a.out/'masks.json',obj)
    print(json.dumps({k:v for k,v in obj.items() if k not in ('rows','pathways')}|{'rows':len(rows),'mask_sha256':sha(a.out/'masks.json')}))
def run(a):
    obj=json.loads(a.masks.read_text());require(obj['status']=='reactome_pathway_plan','bad mask plan')
    mm.FAMILIES=('pathway',);mm.KS=tuple(obj['levels']);mm.run(a)
def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['plan','run']);p.add_argument('--mapping',type=Path,required=True);p.add_argument('--models',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--matrix',type=Path);p.add_argument('--masks',type=Path);p.add_argument('--model',choices=mm.NAMES);p.add_argument('--rational',type=Path);a=p.parse_args()
    if a.mode=='plan':plan(a)
    else:run(a)
if __name__=='__main__':main()
