"""Editorial figure suite. Read locked public evidence; never fit or simulate a model."""
from pathlib import Path
import argparse, csv, hashlib, json, subprocess, platform
from fractions import Fraction
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image, ImageDraw
import PIL

ROOT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser()
parser.add_argument('--out',type=Path,required=True)
args=parser.parse_args()
OUT=args.out
OUT.mkdir(parents=True,exist_ok=True)
LOCK=ROOT/'tools/editorial_figure_sources.json'
lock=json.loads(LOCK.read_text())
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def git_blob(p):
    b=p.read_bytes()
    return hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()
def source(k):
    item=lock['sources'][k]
    p=ROOT/item['path']
    if git_blob(p)!=item['blob']: raise ValueError('Source mismatch: '+str(p))
    return p
def data(k): return json.loads(source(k).read_text())
def csvdata(k):
    with source(k).open(newline='') as f: return list(csv.DictReader(f))
for key in lock['sources']: source(key)
INK='#243348'; TEAL='#087D87'; BLUE='#3D5FA4'; ORANGE='#C56B3B'; GOLD='#D4A74B'; PURPLE='#7955A0'; GRAY='#8795A4'; LIGHT='#E8EEF3'; PALE='#EDF6F5'; RED='#A54456'
CM=LinearSegmentedColormap.from_list('editorial',['#F3F7FA','#9CCBD3',TEAL,'#19466D'])
mpl.rcParams.update({'font.family':'Liberation Sans','font.size':7,'axes.labelsize':7,'axes.titlesize':8,'axes.titleweight':'bold','axes.linewidth':.55,'axes.spines.top':False,'axes.spines.right':False,'xtick.labelsize':6.5,'ytick.labelsize':6.5,'xtick.major.size':2.5,'ytick.major.size':2.5,'text.color':INK,'axes.labelcolor':INK,'axes.edgecolor':'#788493','xtick.color':'#435367','ytick.color':'#435367','pdf.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'rankcert-editorial','figure.facecolor':'white','savefig.facecolor':'white'})
checks={}
def fig(h): return plt.figure(figsize=(175/25.4,h/25.4))
def ax(f,xy,title,letter):
    a=f.add_axes(xy); a.set_title(title,loc='left',pad=7)
    a.text(-.13,1.07,letter,transform=a.transAxes,fontsize=10,fontweight='bold',va='bottom',clip_on=False)
    return a
def clean(a): a.set_axis_off(); a.set_xlim(0,1); a.set_ylim(0,1)
def label(a,x,y,s,**kw): a.text(x,y,s,ha=kw.pop('ha','left'),va=kw.pop('va','center'),**kw)
def line(a,x,y,x2,y2,c=GRAY,**kw): a.plot([x,x2],[y,y2],color=c,**kw)
def arrow(a,x,y,x2,y2): a.add_patch(FancyArrowPatch((x,y),(x2,y2),arrowstyle='-|>',mutation_scale=8,lw=.85,color=GRAY))
def box(a,x,y,w,h,s,c=LIGHT):
    a.add_patch(Rectangle((x,y),w,h,facecolor=c,edgecolor='none'))
    label(a,x+w/2,y+h/2,s,ha='center',fontsize=7)
def grid(a,axis='y'): a.set_axisbelow(True); a.grid(axis=axis,color=LIGHT,lw=.55)
def dot(a,x,y,c=TEAL,**kw): a.scatter(x,y,s=21,facecolors=c,edgecolors=c,lw=.8,zorder=4,**kw)
def save(f,n):
    f.canvas.draw()
    for ext in ('pdf','svg','png'):
        meta={'Creator':'RankCert editorial suite','CreationDate':None,'ModDate':None} if ext=='pdf' else {'Date':None} if ext=='svg' else None
        f.savefig(OUT/f'{n}.{ext}',dpi=600,metadata=meta)
    h=f.get_size_inches()[1]*25.4
    with Image.open(OUT/f'{n}.png') as im:
        assert abs(im.width-175/25.4*600)<2 and abs(im.height-h/25.4*600)<2
        assert all(abs(v-600)<1 for v in im.info['dpi'])
        checks[n]={'width_mm':175,'height_mm':h,'png_px':list(im.size),'dpi':600}
    assert 'Liberation Sans' in (OUT/f'{n}.svg').read_text()
    plt.close(f)

# Synthetic worked examples, explicitly separate from empirical evidence.
ranks=np.array([[2,3,1],[1.5,3,1.5],[1,3,2],[1,2.5,2.5],[1,2,3]])
scores=[(2*Fraction(str(a))+Fraction(str(c)))/3 for a,b,c in ranks]
assert scores==[Fraction(5,3),Fraction(3,2),Fraction(4,3),Fraction(3,2),Fraction(5,3)]
f=fig(106); a=f.add_axes([.045,.09,.91,.83]); clean(a)
for x,s,l in [(0,'Incomplete target','a'),(.35,'Exact score sets','b'),(.70,'Shared certification','c')]:
    label(a,x,.95,l,fontsize=10,fontweight='bold'); label(a,x+.035,.95,s,fontsize=8,fontweight='bold')
for i,row in enumerate([[0,2,1],[0,1,None],[2,0,1]]):
    for j,v in enumerate(row):
        x=.035+j*.066; y=.72-i*.091
        a.add_patch(Rectangle((x,y),.060,.078,facecolor=LIGHT if v is None else CM((v+1)/3),edgecolor='white',lw=.7,hatch='///' if v is None else None))
        label(a,x+.03,y+.039,'?' if v is None else str(v),ha='center',color=INK if v is None or v==0 else 'white',fontsize=8)
for j,s in enumerate(['A','B','C']): label(a,.065+j*.066,.835,s,ha='center',fontweight='bold')
label(a,.035,.315,'Synthetic expression / missing values',fontsize=6.5,color=GRAY)
box(a,.035,.16,.20,.105,'Frozen affine rank model',PALE); arrow(a,.135,.31,.135,.27); arrow(a,.245,.55,.34,.55)
for y,vs in [(.74,[.39]),(.59,[.39,.41,.43]),(.44,[.55])]:
    line(a,.365,y,.59,y,LIGHT,lw=1); dot(a,vs,[y]*len(vs))
label(a,.36,.82,'Compatible completions',fontsize=7)
for x,y,s in [(.39,.68,'4/3'),(.41,.53,'4/3, 3/2, 5/3'),(.55,.38,'8/3')]: label(a,x,y,s,ha='center',fontsize=6.5)
label(a,.36,.28,'Discrete attainable scores',fontsize=6.5,color=GRAY)
box(a,.36,.16,.22,.105,'Exact rank bounds',PALE); arrow(a,.595,.55,.69,.55)
for i,(s,x1,x2) in enumerate([('T1: [1, 5/3]',.74,.96),('T2: [4/3, 5/3]',.85,.96),('T: [4/3, 5/3]',.85,.96)]):
    y=.76-i*.11; label(a,.71,y+.04,s,fontsize=6.5); line(a,x1,y,x2,y,TEAL if i==2 else GRAY,lw=3,solid_capstyle='round')
label(a,.71,.43,'Nonempty exact common cutoff',fontsize=6.5)
for x,s,c in [(.71,'Negative','#DDECF3'),(.80,'Abstain','#F8EDD8'),(.89,'Positive','#DDEEE8')]: box(a,x,.31,.085,.075,s,c)
arrow(a,.84,.44,.84,.39); box(a,.71,.16,.265,.105,'Conditional BA extrema',PALE); arrow(a,.84,.30,.84,.27)
label(a,.50,.035,'Synthetic example: f = (2rA + rC)/3  ·  source envelope [0, 1/3]  ·  labels enter BA only',ha='center',fontsize=6.6,color=GRAY)
save(f,'Fig1_framework')

f=fig(101); a=ax(f,[.10,.23,.47,.63],'Five compatible weak orders','a')
names=['C < A < B','C = A < B','A < C < B','A < C = B','A < B < C']
a.imshow(ranks.T,cmap=CM,vmin=1,vmax=3,aspect='auto'); a.set_xticks(range(5),names,rotation=30,ha='right'); a.set_yticks(range(3),['A','B','C']); a.tick_params(length=0); a.spines[:].set_visible(False)
for i in range(3):
    for j in range(5): a.text(j,i,f'{ranks[j,i]:g}',ha='center',va='center',color='white' if ranks[j,i]>=2.5 else INK,fontsize=9,fontweight='bold')
for x in [1,3]: a.add_patch(Rectangle((x-.47,-.47),.94,2.94,fill=False,edgecolor=GOLD,lw=1.8))
a.set_xlabel('Observed A < B; C missing')
b=ax(f,[.66,.24,.29,.61],'Score geometry','b'); b.set_xlim(1.25,2.08); b.set_ylim(0,3.3)
b.set_yticks([.75,1.7,2.65],['Attained\nscores','Exact\nextrema','Pairwise\nbox']); b.set_xticks([4/3,1.5,5/3,2],['4/3','3/2','5/3','2']); b.tick_params(axis='y',length=0); b.spines['left'].set_visible(False); grid(b,'x')
dot(b,[4/3,1.5,5/3],[.75]*3); line(b,4/3,1.7,5/3,1.7,TEAL,lw=4,solid_capstyle='round'); line(b,4/3,2.65,2,2.65,ORANGE,lw=4,solid_capstyle='round'); b.scatter([2],[2.65],marker='x',color=RED,s=32,zorder=5); b.set_xlabel('Affine score'); b.text(1.99,3.03,'Infeasible',ha='right',color=RED,fontsize=6.5)
f.text(.10,.07,'Synthetic example: f = (2rA + rC)/3; ties preserve average ranks.',fontsize=7,color=GRAY)
save(f,'Fig2_rank_completion')

f=fig(119); a=ax(f,[.12,.57,.34,.30],'Envelope width 1/4: connected','a'); b=ax(f,[.60,.57,.34,.30],'Envelope width 1/10: disconnected','b')
for q,w in [(a,.25),(b,.1)]:
    q.set_xlim(.18,1.06); q.set_ylim(-.4,3.6); q.set_yticks([0,1,2,3],['Union','1 (strict)','3/4 (tie)','1/2 (strict)']); q.set_xticks([.25,.5,.75,1],['1/4','1/2','3/4','1']); q.spines['left'].set_visible(False); q.tick_params(axis='y',length=0); grid(q,'x')
    for i,s in enumerate([1,.75,.5]): line(q,s-w,i+1,s,i+1,GOLD if i==1 else BLUE,lw=3,solid_capstyle='round')
    for lo,hi in ([(.25,1)] if w==.25 else [(s-w,s) for s in [.5,.75,1]]): line(q,lo,0,hi,0,TEAL,lw=4,solid_capstyle='round')
    q.set_xlabel('Candidate cutoff')
c=ax(f,[.12,.15,.82,.27],'Nonempty outer intersection need not be feasible','c'); c.set_xlim(-3.83,-2.9); c.set_ylim(-.6,3.5)
c.set_yticks([0,1,2,3],['Outer intersection','Exact intersection','Reference 2','Reference 1']); c.set_xticks([-11/3,-3.5,-10/3,-3],['−11/3','−7/2','−10/3','−3']); c.spines['left'].set_visible(False); c.tick_params(axis='y',length=0); grid(c,'x'); line(c,-11/3,3,-3,3,GRAY,lw=2,ls='--'); dot(c,[-11/3,-10/3,-3],[3]*3); dot(c,[-3.5],[2],BLUE); c.scatter([-3.5],[0],marker='x',color=RED,s=35); c.text(-3.48,1,'Empty',fontsize=7,color=TEAL,va='center'); c.text(-3.47,0,'spurious candidate',color=RED,va='center'); c.set_xlabel('Candidate cutoff (point envelope)')
f.text(.12,.035,'Synthetic examples; sufficient half-gap gate failure alone does not establish disconnection.',color=GRAY,fontsize=6.5)
save(f,'Fig3_shared_threshold')

# Empirical values are parsed directly, never transcribed into plotting source.
fixed=csvdata('fixed'); shared=csvdata('shared')
def index(rows): return {(v['dataset'],int(v['missing']),v['method']):v for v in rows}
fi=index(fixed); si=index(shared)
f=fig(123)
for i,name in enumerate(['Osimertinib','Khan']):
    ks=sorted({k for d,k,m in fi if d==name and m=='Exact'})
    rr=[(fi[name,k,'Exact'],fi[name,k,'Box']) for k in ks]
    assert all(e['cases']==o['cases'] for e,o in rr)
    n=np.array([int(e['cases']) for e,o in rr]); e=np.array([int(e['accepted']) for e,o in rr]); o=np.array([int(o['accepted']) for e,o in rr])
    y=.60-i*.43; a=ax(f,[.10,y,.35,.29],name+' · fixed cutoff','ac'[i]); b=ax(f,[.58,y,.33,.29],name+' · reference-assisted','bd'[i]); pos=np.arange(len(ks))
    a.barh(pos,100*e/n,color=TEAL,height=.52); a.barh(pos,100*o/n,color=ORANGE,height=.21); a.set_yticks(pos,ks); a.invert_yaxis(); a.set_xlim(0,108); a.set_xticks([0,25,50,75,100]); a.set_xlabel('Certified coverage (%)'); a.set_ylabel('Missing genes'); grid(a,'x')
    for j,(en,on) in enumerate(zip(e/n,o/n)): a.text(en*100+1.1,j,f'+{100*(en-on):.1f}',va='center',fontsize=6,color=TEAL)
    sk=sorted({k for d,k,m in si if d==name and m=='Shared'})
    for j,k in enumerate(sk):
        s=si[name,k,'Shared']; v=si[name,k,'Independent']
        assert s['evaluation_cases']==v['evaluation_cases']
        line(b,100*float(v['mean_lower']),j+.13,100*float(v['mean_upper']),j+.13,ORANGE,lw=2.6,solid_capstyle='round')
        line(b,100*float(s['mean_lower']),j-.13,100*float(s['mean_upper']),j-.13,TEAL,lw=2.6,solid_capstyle='round')
        b.text(103,j,f"{100*int(s['invariant_accepted'])/int(s['evaluation_cases']):.1f}",va='center',fontsize=6.5,color=BLUE)
    b.set_yticks(range(len(sk)),sk); b.invert_yaxis(); b.set_xlim(0,100); b.set_xticks([0,25,50,75,100]); b.set_xlabel('Mean conditional BA endpoints (%)'); grid(b,'x'); b.text(1.015,1.04,'Inv. %',transform=b.transAxes,fontsize=6,color=BLUE)
f.text(.10,.965,'Exact / shared',color=TEAL,fontweight='bold'); f.text(.28,.965,'Box / independent',color=ORANGE,fontweight='bold'); f.text(.58,.965,'Inv. = shared invariant coverage',color=BLUE)
f.text(.10,.035,'+ values: coverage gain (pp). Repeated masks are not independent profiles; BA bounds are not CIs.',color=GRAY,fontsize=6.5)
save(f,'Fig4_matched_benchmarks')

audit=data('mile'); counts=audit['counts']; N,E,B,EW,BW=[counts[k] for k in ['n','exact','box','exact_wrong','box_wrong']]
ref=data('reference'); orig=next(v for v in ref['results'] if v['reference_size']=='original2')
rr=sorted([v for v in ref['results'] if v['reference_size']!='original2'],key=lambda v:int(v['reference_size']))
R=np.array([[int(v['reference_size']),v['coverage'],v['mean_ba_width'],v['mean_independent_ba_width']] for v in rr])
assert N==1088640 and audit['profile_gain']['n']==672 and E-B==counts['extra']
f=fig(119); a=ax(f,[.09,.60,.41,.28],'Evaluation-only certification','a'); b=ax(f,[.62,.60,.32,.28],'Error among certified','b'); x=np.arange(2)
a.barh(x,np.array([E,B])/N*100,color=[TEAL,ORANGE],height=.46); a.set_yticks(x,['Exact','Box']); a.invert_yaxis(); a.set_xlim(0,65); a.set_xlabel('Coverage (%)'); grid(a,'x')
for i,v in enumerate([E,B]): a.text(v/N*100+1,i,f'{v/N*100:.1f}%',va='center',fontsize=7,fontweight='bold')
b.barh(x,[100*EW/E,100*BW/B],color=[TEAL,ORANGE],height=.46); b.set_yticks(x,['Exact','Box']); b.invert_yaxis(); b.set_xlim(0,1.3); b.set_xlabel('Selective error (%)'); grid(b,'x')
for i,(v,n) in enumerate([(EW,E),(BW,B)]): b.text(100*v/n+.025,i,f'{100*v/n:.2f}',va='center',fontsize=7)
c=ax(f,[.09,.17,.40,.27],'Reference-set sensitivity','c'); d=ax(f,[.61,.17,.33,.27],'Conditional BA width','d'); z=np.arange(len(R)); oi=list(R[:,0]).index(2)
c.bar(z,R[:,1]*100,color=BLUE,width=.58); c.scatter([oi],[100*orig['coverage']],marker='D',facecolors='white',edgecolors=BLUE,zorder=4,s=20); c.set_xticks(z,[str(int(v)) for v in R[:,0]]); c.set_ylabel('Invariant coverage (%)'); c.set_xlabel('Known-negative references'); c.set_ylim(0,25); grid(c)
d.fill_between(z,R[:,2]*100,R[:,3]*100,color=LIGHT); d.plot(z,R[:,2]*100,'o-',color=TEAL,ms=3,label='Shared'); d.plot(z,R[:,3]*100,'s-',color=ORANGE,ms=3,label='Independent'); d.scatter([oi,oi],[100*orig['mean_ba_width'],100*orig['mean_independent_ba_width']],marker='D',facecolors='white',edgecolors=[TEAL,ORANGE],zorder=5,s=20); d.set_xticks(z,[str(int(v)) for v in R[:,0]]); d.set_ylim(0,105); d.set_ylabel('Mean width (pp)'); d.set_xlabel('Known-negative references'); d.legend(frameon=False,fontsize=6,loc='lower left'); grid(d)
f.text(.09,.955,f"{audit['profile_gain']['n']} evaluation profiles  ·  {N:,} repeated cases",fontsize=7,color=GRAY)
f.text(.09,.515,f"+{E-B:,} certified cases  ·  {counts['strict_shared_tightening']:,} / {counts['scenarios']:,} scenarios with strictly tighter shared BA",fontsize=7,fontweight='bold',color=TEAL)
f.text(.09,.06,f"Separate sensitivity holdout: {sum(ref['holdout'].values())} profiles; {ref['reference_config_scenarios']:,} configurations; diamond = original reference pair.",fontsize=6.4,color=GRAY)
f.text(.09,.025,'Platform stress: 55/100 genes absent → zero coverage and BA [0, 1] in all three models.',fontsize=6.4,color=RED)
save(f,'Fig5_mile_validation')

scale=data('scale')['result']['aggregate']; rss=data('rss')['result']['aggregate']
methods=['hull','chain','dp','box','rational','integer']; cols=[GRAY,BLUE,PURPLE,ORANGE,TEAL,INK]; marks=['o','v','^','s','D','P']
f=fig(88); a=ax(f,[.10,.23,.38,.60],'Median runtime','a'); b=ax(f,[.59,.23,.35,.60],'Maximum incremental RSS','b')
for j,m in enumerate(methods):
    for q,rows,key,unit in [(a,scale,'median_ms',1),(b,rss,'max_peak_above_reset',2**20)]:
        v=sorted([x for x in rows if x['method']==m],key=lambda x:x['p'])
        q.plot([x['p'] for x in v],[x[key]/unit for x in v],marker=marks[j],color=cols[j],lw=1.05,ms=3.5,label=m,ls='--' if j in [0,1,2] else '-')
for q,yl in [(a,'Time (ms)'),(b,'RSS above reset (MiB)')]:
    q.set_xscale('log'); q.set_yscale('log'); q.set_xticks([100,1000,10000],['100','1k','10k']); q.set_xlabel('Panel size'); q.set_ylabel(yl); grid(q)
f.legend(*a.get_legend_handles_labels(),loc='upper center',ncol=6,frameon=False,fontsize=7,bbox_to_anchor=(.53,.995))
f.text(.10,.045,'Separate synthetic audits: 30 runtime / 6 memory inputs per cell. Curves stop at protocol caps.',color=GRAY,fontsize=6.5)
save(f,'FigS1_scalability')

raw=data('masks'); models=['linear_svm','logistic','nearest_centroid']; fam=['random','weight','low_expression','high_expression']; rows=[]
for m in models:
    agg=next(j['result']['aggregate'] for j in raw['jobs'].values() if j.get('result',{}).get('model')==m)
    for family in fam: rows.append([next(v for v in agg if v['family']==family and v['k']==k) for k in [7,10,20,30]])
assert sum(v['score_cases'] for row in rows for v in row)==raw['totals']['n']==970560
A=np.array([[100*v['exact']['accepted']/v['score_cases'] for v in row] for row in rows]); G=np.array([[100*(v['exact']['accepted']-v['box']['accepted'])/v['score_cases'] for v in row] for row in rows]); W=np.array([[100*(v['independent_mean_width']-v['shared_mean_width']) for v in row] for row in rows])
f=fig(132); cm2=LinearSegmentedColormap.from_list('gain',['#F4F7FA','#A8BCE0',BLUE]); cm3=LinearSegmentedColormap.from_list('width',['#FAF5EF','#E8BA8F','#A84D2E'])
for j,(v,cm,mx,ttl) in enumerate([(A,CM,100,'Exact coverage (%)'),(G,cm2,35,'Coverage gain (pp)'),(W,cm3,55,'BA width reduction (pp)')]):
    a=ax(f,[.19+j*.265,.36,.235,.54],ttl,'abc'[j]); im=a.imshow(v,cmap=cm,vmin=0,vmax=mx,aspect='auto'); a.set_xticks(range(4),[7,10,20,30]); a.set_yticks(range(12),['Random','Weight','Low expr.','High expr.']*3 if j==0 else ['']*12); a.tick_params(length=0); a.spines[:].set_visible(False)
    for i in range(12):
        for k in range(4): a.text(k,i,'0' if v[i,k]==0 else '<.1' if v[i,k]<.1 else f'{v[i,k]:.1f}',ha='center',va='center',fontsize=6.4,color='white' if v[i,k]/mx>.67 else INK)
    for i in [3.5,7.5]: a.axhline(i,color='white',lw=2.2)
    cax=f.add_axes([.19+j*.265,.315,.235,.012]); cb=f.colorbar(im,cax=cax,orientation='horizontal',ticks=[0,mx]); cb.outline.set_visible(False); cb.ax.tick_params(labelsize=6,length=0)
for i,s in enumerate(['Linear SVM','Logistic','Nearest centroid']): f.text(.032,.81-i*.18,s,rotation=90,va='center',ha='center',fontsize=7,fontweight='bold')
f.text(.19,.985,'Original controlled-mask scope: 674 profiles (includes references), 970,560 repeated cases',fontsize=6.5,color=GRAY)
a=ax(f,[.15,.10,.53,.15],'Coverage–error trade-off','d')
for meth,c,mark in [('exact',TEAL,'o'),('box',ORANGE,'s')]:
    xx=[]; yy=[]
    for row in rows:
        for v in row:
            n=v[meth]['accepted']
            if n: xx.append(100*n/v['score_cases']); yy.append(100*v[meth]['wrong']/n)
    a.scatter(xx,yy,s=11,marker=mark,facecolor=c if meth=='exact' else 'none',edgecolor=c,lw=.6,label=meth.capitalize())
a.set_xlim(0,100); a.set_ylim(0,2.6); a.set_xlabel('Coverage (%)'); a.set_ylabel('Selective error (%)'); grid(a); f.text(.73,.22,'Exact / Box',fontsize=7,fontweight='bold'); f.text(.73,.17,'Each point = stratum',fontsize=6.5); f.text(.73,.13,'Zero accepted omitted',fontsize=6.5,color=GRAY); a.legend(frameon=False,fontsize=6,loc='upper left')
save(f,'FigS2_mask_atlas')

files=sorted(OUT.glob('Fig*.png')); assert len(files)==7
canvas=Image.new('RGB',(2300,810*4),'#e9edf0')
for i,q in enumerate(files):
    with Image.open(q) as original: im=original.convert('RGB')
    im.thumbnail((1100,760)); card=Image.new('RGB',(1150,810),'white'); card.paste(im,((1150-im.width)//2,35)); ImageDraw.Draw(card).text((22,12),q.stem,fill=INK); canvas.paste(card,((i%2)*1150,(i//2)*810))
canvas.save(OUT/'overview.png')
outputs={p.name:digest(p) for p in sorted(OUT.glob('Fig*.*'))}
outputs['overview.png']=digest(OUT/'overview.png')
assert len(outputs)==22
manifest={'status':'author_review_candidate','source_commit':lock['source_commit'],'source_blobs':lock['sources'],'source_sha256':{v['path']:digest(ROOT/v['path']) for v in lock['sources'].values()},'generator_sha256':digest(Path(__file__)),'environment':{'python':platform.python_version(),'matplotlib':mpl.__version__,'numpy':np.__version__,'Pillow':PIL.__version__},'checks':checks,'outputs':outputs}
(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print('Rendered and verified dimensions/DPI of',len(files),'figures')
