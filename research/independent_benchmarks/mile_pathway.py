"""Reactome membership-only mask planning, before masked target evaluation."""
import argparse,hashlib,json,urllib.request,urllib.error,time
from collections import defaultdict
from pathlib import Path
import numpy as np
import mile_masks as mm
from mile_affine import require,write_json,sha
URL='https://reactome.org/download/current/NCBI2Reactome_All_Levels.txt'
VERSION='https://reactome.org/ContentService/data/database/version'
def request(url,timeout):
    req=urllib.request.Request(url,headers={'Accept':'text/plain','User-Agent':'RankCert-research/1.0 (public scientific reproducibility)'})
    return urllib.request.urlopen(req,timeout=timeout)
def version():
    try:
        with request(VERSION,60) as f:
            v=f.read().decode().strip()
            require(v.isdigit(),'invalid Reactome version')
            return v
    except (urllib.error.URLError,TimeoutError) as exc:
        print('Reactome version service unavailable:',str(exc),flush=True)
        return None
def mapping_response():
    # Same official all-level Entrez mapping on official download hosts.
    failures=[]
    for url in (URL,'https://download.reactome.org/current/NCBI2Reactome_All_Levels.txt','https://release.reactome.org/download/current/NCBI2Reactome_All_Levels.txt'):
        try:
            return url,request(url,180)
        except (urllib.error.URLError,TimeoutError) as exc:
            failures.append(f'{url}: {exc}')
    raise RuntimeError('Official Reactome mapping unavailable: '+'; '.join(failures))
def plan(a):
    models,_,_=mm.load(a);panel=models[0]['panel'];ix={str(p['entrez']):i for i,p in enumerate(panel)}
    v=version()
    pathways=defaultdict(set);names={};h=hashlib.sha256()
    source_url,response=mapping_response()
    with response as f:
        last_modified=f.headers.get('Last-Modified'); final_url=f.geturl()
        source_bytes=0
        for line in f:
            h.update(line);source_bytes+=len(line);parts=line.decode().rstrip('\r\n').split('\t')
            require(len(parts)==6,'unexpected Reactome column count')
            gene,pid,link,name,evidence,species=parts
            if species=='Homo sapiens' and pid.startswith('R-HSA-') and gene in ix:
                pathways[pid].add(ix[gene]);names[pid]=name
    after=version()
    require(v is None or after is None or after==v,'release changed during download')
    require(source_bytes>1000000 and len(pathways)>0,'mapping empty or incomplete')
    verified_release=v if v is not None and v==after else None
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
    obj=dict(status='reactome_pathway_plan',models_sha256=mm.MODEL_SHA,release=verified_release,version_before=v,version_after=after,source_url=source_url,final_url=final_url,last_modified=last_modified,source_bytes=source_bytes,source_sha256=h.hexdigest(),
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
