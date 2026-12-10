"""Metadata-only MILE second gate: class/specimen cross-tabs, relation and annotation inventory."""
import argparse,csv,gzip,hashlib,io,json,re,urllib.request
from collections import Counter,defaultdict
from pathlib import Path
from mile_metadata import read_header,audit,EXPECTED
def fetch(url):
    return urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'RankCert-provenance/1.0'}),timeout=120)
def nonempty(v): return v.strip() not in ('','NA','---','null')
def lineage(v):
    if v.startswith('AML '): return 'AML'
    if re.search(r'(^|[- /])ALL( |$|/)',v): return 'ALL'
    return 'excluded'
def summarize(fields,acc):
    _,ids=audit(fields,acc,*EXPECTED[acc]); n=len(ids)
    meta=[{} for _ in range(n)]
    for row in fields['!Sample_characteristics_ch1']:
        for i,x in enumerate(row):
            key,sep,val=x.partition(':')
            if sep and val.strip():
                key=key.strip().casefold(); val=val.strip()
                if key in meta[i] and meta[i][key]!=val: raise ValueError('conflicting metadata')
                meta[i][key]=val
    joint=Counter((r['leukemia class'],r['sample type']) for r in meta)
    endpoints=Counter((lineage(r['leukemia class']),r['sample type']) for r in meta)
    rel=[set() for _ in range(n)]
    for row in fields.get('!Sample_relation',[]):
        if len(row)!=n: raise ValueError('relation length mismatch')
        for i,v in enumerate(row):
            if nonempty(v):rel[i].add(v.strip())
    types=Counter(v.split(':',1)[0].strip() for values in rel for v in values)
    biosample={x for values in rel for v in values for x in re.findall(r'SAM[NED][A-Z]?\d+',v,re.I)}
    title=fields['!Sample_title'][0]; pattern=Counter(re.sub(r'\d+','#',v) for v in title)
    contact=fields.get('!Sample_contact_institute',[])
    contacts=Counter(x for row in contact for x in row if nonempty(x))
    return dict(accession=acc,class_by_specimen=[{'class':c,'specimen':s,'n':v} for (c,s),v in sorted(joint.items())],
      lineage_by_specimen=[{'lineage':c,'specimen':s,'n':v} for (c,s),v in sorted(endpoints.items())],
      relation_nonempty_profiles=sum(bool(v) for v in rel),relation_type_counts=dict(types),unique_biosample_accessions=len(biosample),
      title_patterns=dict(pattern),contact_institute_distinct=len(contacts),contact_institute_counts=sorted(contacts.values(),reverse=True)),biosample
def metadata(acc):
    url=f'https://ftp.ncbi.nlm.nih.gov/geo/series/GSE13nnn/{acc}/matrix/{acc}_series_matrix.txt.gz'
    with fetch(url) as r,gzip.GzipFile(fileobj=r) as g: fields,sha,size=read_header(g)
    rep,bio=summarize(fields,acc);rep.update(url=url,header_sha256=sha);return rep,bio
def platform(acc):
    group='GPLnnn' if acc=='GPL570' else 'GPL7nnn'
    url=f'https://ftp.ncbi.nlm.nih.gov/geo/platforms/{group}/{acc}/soft/{acc}_family.soft.gz'
    digest=hashlib.sha256(); lines=[]; started=False; ended=False
    with fetch(url) as r,gzip.GzipFile(fileobj=r) as g:
        for line in g:
            if line.strip().lower()==b'!platform_table_begin': started=True
            if started: digest.update(line)
            if line.strip().lower()==b'!platform_table_end': ended=True;break
            if started and not line.startswith(b'!platform_table_begin'): lines.append(line.decode('utf-8-sig'))
    if not started or not ended or not lines: raise ValueError('missing annotation table')
    rd=csv.DictReader(lines,delimiter='\t',quoting=csv.QUOTE_NONE);rows={}
    for r in rd:
        key=r['ID']
        if key in rows: raise ValueError('duplicate probe ID')
        rows[key]=r
    return rows,dict(url=url,columns=rd.fieldnames,rows=len(rows),table_sha256=digest.hexdigest())
def tokens(v): return set(re.findall(r'[A-Za-z]{1,4}_?\d+(?:\.\d+)?',v or ''))
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    r1,b1=metadata('GSE13159');r2,b2=metadata('GSE13164')
    src,sp=platform('GPL570');tgt,tp=platform('GPL7473')
    src={k:v for k,v in src.items() if not k.startswith('AFFX') and str(v.get('SPOT_ID','')).lower()!='control'}
    tgt={k:v for k,v in tgt.items() if not k.startswith('AFFX') and str(v.get('SPOT_ID','')).lower()!='control'}
    ix=defaultdict(set)
    for k,v in src.items():
        for t in tokens(v.get('GB_ACC','')): ix[t].add(k)
    same=set(src)&set(tgt); confirmed=[]; candidates=[]
    for k,v in sorted(tgt.items()):
        ac=tokens(v.get('GB_ACC','')); match=set().union(*(ix.get(t,set()) for t in ac)) if ac else set()
        candidates.append(len(match))
        if k in same and ac & tokens(src[k].get('GB_ACC','')):
            gene=src[k].get('ENTREZ_GENE_ID','').strip()
            if re.fullmatch(r'\d+',gene):confirmed.append((k,gene))
    counts=Counter(v for _,v in confirmed)
    out=dict(status='mapping_inventory_only_not_approved',stages=[r1,r2],cross_stage_biosample_overlap=len(b1&b2),
      platform={'source':sp,'target':tp,'source_noncontrol_probes':len(src),'target_noncontrol_probes':len(tgt),
      'same_probe_ids':len(same),'target_accession_candidate_counts':dict(Counter(candidates)),
      'same_id_accession_single_entrez':len(confirmed),'unique_genes':len(counts),'genes_with_one_confirmed_probe':sum(n==1 for n in counts.values())},
      limitations=['BioSample disjointness not patient disjointness','submission contact is not collection center','GenBank/probe match not proof of identical sequence or measurement','no expression evaluated'])
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open('x') as f:json.dump(out,f,indent=2);f.write('\n')
    print(json.dumps(out))
if __name__=='__main__':main()
