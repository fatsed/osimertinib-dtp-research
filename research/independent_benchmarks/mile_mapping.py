"""Freeze annotation-only MILE mapping and audit actual matrix axes, without parsing expression values."""
import argparse,csv,gzip,hashlib,json,re
from collections import Counter,defaultdict
from pathlib import Path
from mile_metadata import EXPECTED,read_header,audit
from mile_provenance import fetch,platform,tokens,lineage

PINNED_HEADERS={'GSE13159':'765d2bd818f3bf661b60e03b8ed76466cf901efeabdc07b355075e71ff1bf630',
'GSE13164':'da5820afc8c0530a6ca2a1bab28a35d4596622c70b670071e7a75c6993d65fbd'}
PINNED_ANNOTATION={'GPL570':'8f9d4b684160319c0e452f6639312759502a3937c50651e414dce2d1563fb569',
'GPL7473':'770bda39e13c27ad9c78ac7f3be247fbd5311d0a5f6067b29263904da448671c'}
def clean(rows):
    return {k:v for k,v in rows.items() if not k.startswith('AFFX') and str(v.get('SPOT_ID','')).strip().lower()!='control'}
def gene(v):
    g=v.get('ENTREZ_GENE_ID','').strip()
    return g if re.fullmatch(r'[1-9][0-9]*',g) else None
def priority(p):
    # Prefer a conventional specific _at suffix over _s_at/_x_at; not proof of specificity.
    return (p.endswith(('_s_at','_x_at')),p)
def representatives(probes):
    groups=defaultdict(list)
    for p,g in probes.items():groups[g].append(p)
    return {g:min(pp,key=priority) for g,pp in groups.items()}
def mapping(src,tgt):
    src,tgt=clean(src),clean(tgt)
    eligible={p:gene(v) for p,v in src.items() if gene(v)}
    shared={}; reasons=Counter()
    for p,v in tgt.items():
        if p not in src:reasons['id_absent_source']+=1
        elif not tokens(v.get('GB_ACC','')) & tokens(src[p].get('GB_ACC','')):reasons['accession_not_corroborated']+=1
        elif p not in eligible:reasons['source_entrez_not_single']+=1
        else:shared[p]=eligible[p];reasons['accepted_identifier_candidate']+=1
    full=representatives(eligible); common=representatives(shared)
    return full,common,shared,reasons
def matrix_axes(acc):
    url=f'https://ftp.ncbi.nlm.nih.gov/geo/series/GSE13nnn/{acc}/matrix/{acc}_series_matrix.txt.gz'
    with fetch(url) as response,gzip.GzipFile(fileobj=response) as stream:
        fields,sha,_=read_header(stream)
        audit(fields,acc,*EXPECTED[acc])
        if sha!=PINNED_HEADERS[acc]:raise ValueError('header changed; review before proceeding')
        ids=fields['!Sample_geo_accession'][0]
        header=next(csv.reader([stream.readline().decode().rstrip('\r\n')],delimiter='\t'))
        if header!=['ID_REF',*ids]:raise ValueError('matrix columns not equal to metadata IDs/order')
        meta=[{} for _ in ids]
        for row in fields['!Sample_characteristics_ch1']:
            for i,x in enumerate(row):
                k,sep,v=x.partition(':')
                if sep:
                    k=k.strip().casefold();v=v.strip()
                    if k in meta[i] and meta[i][k]!=v:raise ValueError('conflicting sample metadata')
                    meta[i][k]=v
        selected=[(gsm,lineage(m['leukemia class']),m['leukemia class']) for gsm,m in zip(ids,meta) if m['sample type']=='bone marrow' and lineage(m['leukemia class']) in ('AML','ALL')]
        seen=set(); digest=hashlib.sha256(); ended=False
        for row in stream:
            digest.update(row)
            if row.strip()==b'!series_matrix_table_end':ended=True;break
            if row.count(b'\t')!=len(ids):raise ValueError('matrix row width mismatch')
            p=row.split(b'\t',1)[0].decode().strip('"')
            if not p or p in seen:raise ValueError('duplicate or empty probe row')
            seen.add(p)
        if not ended:raise ValueError('no matrix end marker')
    counts=Counter(v for _,v,_ in selected)
    if set(counts)!={'AML','ALL'} or min(counts.values())<50:raise ValueError('class-count gate failed')
    return seen,selected,dict(accession=acc,columns=len(ids),rows=len(seen),header_sha256=sha,matrix_body_sha256=digest.hexdigest(),bone_marrow_counts=dict(counts),excluded=len(ids)-len(selected))
def key(s):return hashlib.sha256(('RankCert-MILE-v1:'+s).encode()).hexdigest()
def splits(source,target):
    rows=[]
    for cls in ('AML','ALL'):
        members=sorted([v for v in source if v[1]==cls],key=lambda x:(key(x[0]),x[0]))
        n=len(members)//5
        rows.extend((g,c,sub,'source_calibration' if i<n else 'source_train') for i,(g,c,sub) in enumerate(members))
    neg=sorted([v for v in target if v[1]=='ALL'],key=lambda x:(key(x[0]),x[0]))
    refs={v[0] for v in neg[:2]}
    rows.extend((g,c,sub,'target_reference' if g in refs else 'target_evaluation') for g,c,sub in target)
    if len({v[0] for v in rows})!=len(rows):raise ValueError('duplicate GSM across splits')
    return sorted(rows)
def write_csv(path,header,rows):
    with path.open('x',newline='') as f:
        w=csv.writer(f);w.writerow(header);w.writerows(rows)
def self_test():
    def s(g,a):return {'ENTREZ_GENE_ID':g,'GB_ACC':a}
    src={'a_s_at':s('1','NM_001'),'b_at':s('1','NM_002'),'c_at':s('2','NM_003'),'d_at':s('3 /// 4','NM_004')}
    tgt={'a_s_at':{'GB_ACC':'NM_001'},'c_at':{'GB_ACC':'NM_999'},'d_at':{'GB_ACC':'NM_004'}}
    f,c,m,why=mapping(src,tgt)
    assert f=={'1':'b_at','2':'c_at'} and c=={'1':'a_s_at'} and m=={'a_s_at':'1'}
    assert why=={'accepted_identifier_candidate':1,'accession_not_corroborated':1,'source_entrez_not_single':1}
    print('mapping fixture passed')
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path);p.add_argument('--self-test',action='store_true');a=p.parse_args()
    if a.self_test:self_test();return
    if a.out is None:p.error('--out required')
    src,sp=platform('GPL570');tgt,tp=platform('GPL7473')
    for acc,info in [('GPL570',sp),('GPL7473',tp)]:
        if info['table_sha256']!=PINNED_ANNOTATION[acc]:raise ValueError('annotation digest changed')
    sr,ss,si=matrix_axes('GSE13159');tr,ts,ti=matrix_axes('GSE13164')
    if not sr<=src.keys() or not tr<=tgt.keys():raise ValueError('matrix probe IDs not in platform')
    full,common,shared,reasons=mapping({k:v for k,v in src.items() if k in sr},{k:v for k,v in tgt.items() if k in tr})
    if len(common)<100 or len(full)<100:raise ValueError('insufficient panel universe')
    split=splits(ss,ts)
    rows=[(g,p,p if p in shared else '') for g,p in sorted(full.items(),key=lambda z:int(z[0]))]
    commonrows=[(g,p,p) for g,p in sorted(common.items(),key=lambda z:int(z[0]))]
    a.out.mkdir(parents=True,exist_ok=False)
    write_csv(a.out/'source_full_mapping.csv',['entrez','source_probe','target_probe'],rows)
    write_csv(a.out/'common_mapping.csv',['entrez','source_probe','target_probe'],commonrows)
    write_csv(a.out/'sample_roles.csv',['gsm','lineage','subtype','role'],split)
    report=dict(status='identifier_mapping_axes_only_no_expression_performance',source=si,target=ti,annotation={'source':sp,'target':tp},
      mapping={'source_full_genes':len(full),'common_genes':len(common),'source_full_representative_observed_on_target':sum(bool(t) for _,_,t in rows),
      'source_full_representative_missing_on_target':sum(not t for _,_,t in rows),'candidate_shared_probes':len(shared),'reasons':dict(reasons)},
      roles=[dict(role=k[0],lineage=k[1],n=v) for k,v in sorted(Counter((r[3],r[1]) for r in split).items())],
      files={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(a.out.glob('*.csv'))},
      limitations=['row IDs and field counts checked; expression values not parsed or validated','identifier-level correspondence only; no direct probe sequence equivalence','GSM-level split not patient or center grouping','target labels used only for fixed endpoint and explicitly reference-assisted role assignment'])
    with (a.out/'summary.json').open('x') as f:json.dump(report,f,indent=2);f.write('\n')
    print(json.dumps(report))
if __name__=='__main__':main()
