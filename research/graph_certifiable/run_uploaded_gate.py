"""Run the frozen retrospective graph gate on the public GEO supplement.
No need for historical local metadata. Explicitly maps main-condition titles
to GSMs using the GSE193258 series record; not a historical manifest replay.
"""
import hashlib,json,sys
from pathlib import Path
import numpy as np,pandas as pd
import real_graph_gate as gate
p=Path(sys.argv[1]); out=Path(sys.argv[2]); assert not out.exists()
d=pd.read_csv(p,sep='\t'); assert d.shape==(19712,61) and d.gene.is_unique and d.gene.notna().all() and np.isfinite(d.iloc[:,1:].values).all()
base={'H1975':5777996,'HCC2935':5778011,'HCC827':5778026,'PC9':5778041}
cols=[]; ids=[]; y=[]; g=[]; mapping=[]
for line,b in base.items():
 for state,(label,offset) in enumerate([('DMSO',0),('osi_acute',6),('osi_DTP',9)]):
  for i in range(3):
   col=f'{line}_{label}_{i+1}'; gsm=f'GSM{b+offset+i}'; assert col in d
   cols.append(col); ids.append(gsm); y.append(state); g.append(line); mapping.append({'column':col,'gsm':gsm,'state':state,'line':line})
r=gate.benchmark(d.gene.to_numpy(),ids,d[cols].to_numpy().T,np.array(y),np.array(g)); r['provenance']={'accession':'GSE193258','source':'user-uploaded GEO supplementary file','raw_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'mapping_source':'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE193258','sample_map':mapping,'raw_shape':[19712,60],'selected_shape':[36,19712],'historical_manifest_replay':False,'labels':'GEO reported conditions; duration-confounded'}
with out.open('x') as f:json.dump(r,f,indent=2,default=lambda x:x.item() if hasattr(x,'item') else str(x))
print('saved',out)
