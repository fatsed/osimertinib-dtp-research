"""V8 manuscript artwork: five main figures and one supplementary figure.
All quantitative inputs are frozen public evidence; no solver or model changes.
"""
import plot_publication_suite_v6 as v6
import plot_figure_pilot_v7 as v7
from plot_publication_suite_v5 import *
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator
from matplotlib.text import Annotation

INK="#25292D"
G="#E4E7EA"
STYLE8={"font.family":"Liberation Sans","font.size":8,"text.color":INK,
        "axes.labelcolor":INK,"axes.labelsize":8,"axes.titlesize":9,
        "axes.titleweight":"bold","xtick.labelsize":7.5,"ytick.labelsize":7.5,
        "axes.linewidth":.55,"axes.edgecolor":C,"axes.spines.top":False,
        "axes.spines.right":False,"xtick.color":C,"ytick.color":C,
        "xtick.major.size":2.5,"ytick.major.size":2.5,"grid.color":G,
        "grid.linewidth":.5,"axes.axisbelow":True,"legend.frameon":False,
        "legend.fontsize":7.5,"figure.facecolor":"white","axes.facecolor":"white",
        "savefig.facecolor":"white","pdf.fonttype":42,"svg.fonttype":"none",
        "lines.linewidth":1.25,"lines.markersize":4}

def figmm(h): return plt.figure(figsize=(W,h/25.4))
def blank(fig,rect):
    a=fig.add_axes(rect);a.set(xlim=(0,1),ylim=(0,1));a.axis("off");return a
def title(a,letter,s):
    a.set_title(letter+"   "+s,loc="left",pad=6,fontsize=9,weight="bold")
def seg(a,l,u,y,color=T,ls="-",lw=1.8,marker="o"):
    a.plot([float(l),float(u)],[y,y],color=color,ls=ls,lw=lw,marker=marker,ms=3.2,
           solid_capstyle="butt")
def rule(fig,y):
    fig.add_artist(Line2D([.04,.96],[y,y],transform=fig.transFigure,color=G,lw=.75))

def framework():
    fig=figmm(109)
    a=blank(fig,[.05,.78,.90,.15])
    title(a,"a","Fixed model and uncertainty contract")
    a.text(.01,.61,"Source-only fitting",weight="bold",color=C,va="center")
    a.text(.01,.21,"Ordered panel; fixed weights",color=C,va="center")
    a.annotate("",(.35,.48),(.28,.48),arrowprops={"arrowstyle":"->","color":C,"lw":.8})
    a.text(.37,.45,r"$f(x)=\beta+p^{-1}\sum_j w_jr_j(x)$",fontsize=11,va="center")
    a.text(.77,.62,"Reference envelope",weight="bold",color=C)
    a.text(.77,.19,r"$[a,b]$ (assumed)",fontsize=9)
    rule(fig,.755)
    a=blank(fig,[.05,.43,.42,.26]);title(a,"b","Incomplete specimen")
    # Synthetic weak orders use the same verified example as Figure 2.
    scores=v3.theory.attainable([2,0,1],[0,1,None])
    assert scores==[F(4,3),F(3,2),F(5,3)]
    for x,l in zip((.13,.50,.87),("A","B","C")):
        a.add_patch(Rectangle((x-.058,.72),.116,.19,facecolor=T if l!="C" else "white",
                              edgecolor=T if l!="C" else C,lw=.8,linestyle="-" if l!="C" else "--"))
        a.text(x,.815,l if l!="C" else "?",ha="center",va="center",color="white" if l!="C" else C,weight="bold")
    a.text(.5,.60,"A < B observed; C missing",ha="center")
    a.annotate("",(.50,.35),(.50,.52),arrowprops={"arrowstyle":"->","color":C,"lw":.8})
    a.plot([.18,.50,.82],[.24]*3,"o",color=T,ms=4.5)
    a.text(.18,.08,r"$L_i$",ha="center");a.text(.82,.08,r"$U_i$",ha="center")
    a.text(.50,.00,"Finite attainable score set",ha="center",color=C,fontsize=7.5)
    a=blank(fig,[.53,.43,.42,.26]);title(a,"c","Reference-constrained cutoff")
    a.text(.02,.85,r"$T_r=\bigcup_{s\in S_r}[s-b,s-a]$",fontsize=11)
    for l,u,y,n in ((.17,.74,.61,"1"),(.34,.91,.42,"2")):
        seg(a,l,u,y,color=C);a.text(.02,y,r"$T_"+n+"$",va="center")
    seg(a,.34,.74,.20,lw=3)
    a.text(.02,.20,r"$T$",va="center");a.text(.54,.00,r"$T=\bigcap_r T_r$",ha="center",fontsize=9)
    rule(fig,.39)
    a=blank(fig,[.05,.075,.42,.26]);title(a,"d","Invariant decisions")
    a.add_patch(Rectangle((.52,.16),.16,.66,facecolor=G,edgecolor="none"))
    a.text(.60,.87,"Common cutoff",ha="center",fontsize=7.2,color=C)
    for l,u,y,n,col in ((.24,.45,.68,"Negative",T),(.39,.78,.46,"Abstain",C),(.74,.96,.24,"Positive",T)):
        seg(a,l,u,y,color=col);a.text(.01,y,n,va="center",fontsize=7.6)
    a.text(.5,.00,r"$U_i\leq t_{\min}$   or   $L_i>t_{\max}$",ha="center",fontsize=8)
    a=blank(fig,[.53,.075,.42,.26]);title(a,"e","Conditional balanced accuracy")
    a.text(.02,.87,"Score extrema + cutoff + evaluation labels",fontsize=7.6,color=C)
    for y,tag,desc,col in ((.64,"Exact","Sharp BA extrema",T),(.42,"Outer-only","Conservative, conditional bounds",C),(.20,"Infeasible","No valid certificate",R)):
        a.text(.02,y,tag,weight="bold",color=col,va="center")
        a.text(.35,y,desc,color=col,va="center",fontsize=7.5)
    a.text(.02,.00,"Labels are used for BA only.",color=C,fontsize=7.3)
    fig.text(.05,.026,"Schematic geometry; rational decision convention. Outer-only does not establish feasibility.",color=C,fontsize=7.2)
    return fig

def mechanism():
    w=[2,0,1];x=[0,1,None]
    orders=[(1,2,0),(0,1,0),(0,2,1),(0,1,1),(0,1,2)]
    def ranks(o):return [1+sum(t<v for t in o)+F(o.count(v)-1,2) for v in o]
    rr=[ranks(o) for o in orders]
    s=[sum(i*j for i,j in zip(w,r))/F(3) for r in rr]
    assert s==[F(5,3),F(3,2),F(4,3),F(3,2),F(5,3)]
    assert set(s)==set(v3.theory.attainable(w,x))
    assert rank_bounds(w,x)==(min(s),max(s))
    fig=figmm(108)
    a=fig.add_axes([.12,.52,.83,.31]);title(a,"a","Rank configurations under the same observed order")
    a.set(xlim=(-.55,4.55),ylim=(.67,3.65),xticks=range(5),
          xticklabels=["C < A < B","C = A < B","A < C < B","A < B = C","A < B < C"],
          yticks=[1,1.5,2,2.5,3],ylabel="Average rank")
    a.grid(axis="y")
    for j in (1,3):a.axvspan(j-.38,j+.38,color=G,alpha=.55,zorder=0)
    for i,(m,col) in enumerate(zip(("o","s","D"),(C,C,T))):
        a.plot(range(5),[float(z[i]) for z in rr],ls=(":", "--", "-")[i],
               color=col,marker=m,ms=4.8 if i<2 else 3.3,
               mfc="white" if i<2 else T,mew=.9,zorder=3+i)
    for j,v in enumerate(s):a.text(j,3.38,str(v),ha="center",color=T,weight="bold",fontsize=8)
    fig.text(.12,.945,"Observed A < B; C missing.  Weights (2, 0, 1); intercept 0.",fontsize=8,color=C)
    fig.legend(handles=[Line2D([],[],marker=m,color=col,ls=ls,mfc="white" if i<2 else T,
                  label=l,ms=4) for i,(m,col,ls,l) in enumerate(zip(("o","s","D"),(C,C,T),(":","--","-"),("A observed","B observed","C missing")))],
                  loc="center",bbox_to_anchor=(.54,.407),ncol=3,handlelength=1.8)
    a=fig.add_axes([.24,.13,.70,.195]);title(a,"b","Exact bounds versus pairwise box")
    a.set(xlim=(1.26,2.07),ylim=(-.45,2.45),yticks=[0,1,2],yticklabels=["Pairwise box","Attainable scores","Exact extrema"],
          xticks=[4/3,1.5,5/3,2],xticklabels=["4/3","3/2","5/3","2"],xlabel="Normalized affine score")
    seg(a,min(s),max(s),2)
    a.scatter([float(v) for v in sorted(set(s))],[1]*3,color=T,s=18,zorder=3)
    lo,hi=F(4,3),F(2)
    assert lo==F(3,3)+F(min(2,1)+min(0,1),3) and hi==F(3,3)+F(max(2,1)+max(0,1),3)
    seg(a,lo,hi,0,color=C,ls="--",marker=None)
    a.plot([float(lo),float(hi)],[0,0],ls="none",marker="s",mfc="white",mec=C,ms=3.5)
    a.annotate("Incompatible: C < A and B < C",(2,0),(1.98,.86),ha="right",color=R,
               fontsize=7.6,arrowprops={"arrowstyle":"->","lw":.7,"color":R})
    a.spines["left"].set_visible(False);a.tick_params(axis="y",length=0)
    fig.text(.05,.022,"Synthetic example. Lines between rank configurations guide the eye; they are not continuous completions.",color=C,fontsize=7.1)
    return fig

def geometry():
    fig=v6.geometry()
    fig.set_size_inches(W,124/25.4)
    # Use explicit margins and reserve a top theorem strip; avoid auto-layout expansion.
    fig.set_layout_engine(None)
    a,b=fig.axes
    a.set_position([.24,.53,.70,.30]);b.set_position([.24,.11,.70,.25])
    a.set_title("a   The tie interval closes the strict-order gap",loc="left",pad=6,fontsize=9)
    b.set_title("b   Outer intersection can hide infeasibility",loc="left",pad=6,fontsize=9)
    fig.text(.05,.955,r"$g(S)\leq J/2$",fontsize=12,color=T,weight="bold",va="center")
    fig.text(.24,.957,r"Envelope width $b-a\geq J/2$ is sufficient for connectivity.",fontsize=8.5,va="center")
    fig.text(.24,.920,"Failure of the gate is not proof of disconnection.",fontsize=7.5,color=C)
    fig.text(.05,.022,"Synthetic examples; solid segments are feasible intervals, dashed segments are outer hulls.",color=C,fontsize=7.2)
    return fig

def benchmark():
    fixed,shared=v7.load()
    fig=v7.figure(fixed,shared)
    # Move long lollipop label above the line; make equal endpoints visually distinguishable.
    a,b,c=fig.axes[1:]
    for t in c.texts:
        if isinstance(t,Annotation) and t.get_text()=="82.1":
            t.set_position((-2,6));t.set_ha("right");t.set_va("bottom")
    for l in a.lines:
        if l.get_marker()=="o" and len(l.get_xdata())==1 and float(l.get_xdata()[0])==0:
            l.set_markerfacecolor(R);l.set_markeredgecolor(R)
    return fig

def mile(a,b):
    c=a["counts"];assert c["n"]==672*c["scenarios"] and c["exact"]-c["box"]==c["extra"]
    assert sum(b["holdout"].values())==640
    rows=sorted((r for r in b["results"] if r["reference_size"].isdigit()),key=lambda r:int(r["reference_size"]))
    orig=next(r for r in b["results"] if r["reference_size"]=="original2")
    sizes=[int(r["reference_size"]) for r in rows]
    fig=figmm(127)
    fig.text(.05,.965,"Controlled missingness",weight="bold",fontsize=9)
    fig.text(.95,.965,"672 profiles / 1,620 scenarios",ha="right",color=C,fontsize=7.5)
    for pos,letter,label,vals,xlim,ticks,fmt in (
        ([.16,.69,.35,.16],"a","Certified cases (%)",[100*c["box"]/c["n"],100*c["exact"]/c["n"]],(0,65),[0,20,40,60],".1f"),
        ([.60,.69,.35,.16],"b","Wrong among certified (%)",[100*c["box_wrong"]/c["box"],100*c["exact_wrong"]/c["exact"]],(0,1.35),[0,.4,.8,1.2],".2f")):
        ax=fig.add_axes(pos);title(ax,letter,label)
        ax.set(xlim=xlim,ylim=(-.55,1.55),yticks=[0,1],yticklabels=["Box","Exact"],xticks=ticks)
        for y,val,col,marker in zip((0,1),vals,(C,T),("s","o")):
            ax.plot([0,val],[y,y],color=col,lw=2,solid_capstyle="butt")
            ax.plot(val,y,ls="none",marker=marker,ms=4.5,mfc="white" if y==0 else T,mec=col)
            ax.annotate(format(val,fmt),(val,y),xytext=(4,0),textcoords="offset points",va="center",fontsize=8,color=col)
        ax.grid(axis="x");ax.spines["left"].set_visible(False);ax.tick_params(axis="y",length=0)
    rule(fig,.635)
    fig.text(.05,.606,"Reference sensitivity",weight="bold",fontsize=9)
    fig.text(.95,.606,"Separate 640-profile holdout",ha="right",color=C,fontsize=7.5)
    ax=fig.add_axes([.13,.31,.36,.20]);title(ax,"c","Shared decision coverage")
    ax.plot(sizes,[100*r["coverage"] for r in rows],color=T,marker="o",mfc="white")
    ax.plot(2,100*orig["coverage"],marker="D",color=C,ls="none")
    ax.set(ylabel="Invariant cases (%)",ylim=(0,25),yticks=[0,10,20])
    ax.legend(handles=[Line2D([],[],color=T,marker="o",mfc="white",label="Nested"),Line2D([],[],color=C,marker="D",ls="none",label="Original pair")],loc="upper left",fontsize=7)
    ax2=fig.add_axes([.61,.31,.34,.20]);title(ax2,"d","Conditional BA width")
    for key,col,m,ls,label in (("mean_ba_width",T,"o","-","Shared"),("mean_independent_ba_width",C,"s","--","Independent")):
        ax2.plot(sizes,[100*r[key] for r in rows],color=col,marker=m,ls=ls,mfc="white",label=label)
        ax2.plot(2,100*orig[key],marker="D",color=col,mfc="white",ls="none")
    ax2.set(ylabel="Mean width (pp)",ylim=(0,105),yticks=[0,50,100]);ax2.legend(loc="lower left",fontsize=7)
    for ax in (ax,ax2):
        ax.set_xscale("log",base=2);ax.set(xticks=sizes,xticklabels=[str(n) for n in sizes],xlabel="Known-negative references");ax.grid(axis="y")
    rule(fig,.22)
    ax=blank(fig,[.05,.047,.90,.127]);title(ax,"e","Platform missingness: source-full panel")
    ax.add_patch(Rectangle((.00,.48),.40*.45,.24,facecolor=T,edgecolor=T))
    ax.add_patch(Rectangle((.40*.45,.48),.40*.55,.24,facecolor="white",edgecolor=R,hatch="///",lw=.7))
    ax.text(.09,.60,"45 mapped",ha="center",va="center",color="white",fontsize=7.6)
    ax.text(.29,.32,"55 absent",ha="center",color=R,fontsize=7.5)
    ax.text(.46,.72,"0% fixed / shared coverage",weight="bold",color=R,fontsize=9)
    ax.text(.46,.40,"BA [0, 1] in all three models",fontsize=8)
    ax.text(.46,.10,"Selective error undefined",fontsize=7.5,color=C)
    return fig

def scaling(timing,rss):
    fig=v5.clean_titles(v3.scalability(timing,rss))
    fig.set_size_inches(W,100/25.4)
    # Separate legend from data and preserve log scales / protocol caps.
    fig.set_layout_engine(None)
    for a,rect in zip(fig.axes,([.12,.16,.36,.60],[.59,.16,.36,.60])):
        a.set_position(rect);a.set_title(a.get_title(loc="left"),loc="left",fontsize=9,weight="bold",pad=5)
        a.tick_params(which="minor",length=1.5)
    for l in fig.legends:
        l.set_bbox_to_anchor((.5,.96));l.set_loc("upper center")
    fig.text(.05,.025,"Separate timing and RSS runs. Curves end at protocol caps; no extrapolation.",fontsize=7.2,color=C)
    return fig

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True);args=p.parse_args()
    font=font_manager.findfont(font_manager.FontProperties(family="Liberation Sans"),fallback_to_default=False)
    prior=ROOT/"results/publication_candidates/2026-12-11-suite-v6/manifest.json"
    inputs=json.loads(prior.read_text())["source_sha256"]
    for path,h in inputs.items():assert digest(ROOT/path)==h,path
    # Explicitly pin V7's public aggregate exports too.
    for name,h in v7.LOCK.items():
        path=v7.OLD/name;assert digest(path)==h;inputs[str(path.relative_to(ROOT))]=h
    for path in (prior,Path(__file__).resolve(),ROOT/"tools/plot_figure_pilot_v7.py",
                 ROOT/"docs/FIGURE_SUITE_V8.md"):
        inputs[str(path.relative_to(ROOT))]=digest(path)
    timing,rss=v3.scale.load_scale();(a,b),_=v3.theory.checked_inputs(ROOT)
    out=args.out;out.mkdir(parents=True,exist_ok=False)
    tasks=[("methodological_framework",framework),("rank_completion_mechanism",mechanism),
           ("shared_threshold_geometry",geometry),("matched_benchmark",benchmark),
           ("mile_certification",lambda:mile(a,b)),("scalability_memory",lambda:scaling(timing,rss))]
    sizes={}
    with plt.rc_context(STYLE8):
        for stem,build in tasks:
            fig=build();fig.canvas.draw()
            sizes[stem]=[round(v*25.4,3) for v in fig.get_size_inches()]
            for ext in ("pdf","svg","png"):fig.savefig(out/f"{stem}.{ext}",dpi=600)
            plt.close(fig)
    m={"status":"review_candidate_not_manuscript_freeze","font_family":"Liberation Sans",
       "font_sha256":digest(Path(font)),"matplotlib":matplotlib.__version__,"dpi":600,
       "dimensions_mm":sizes,"source_sha256":inputs,
       "outputs":{p.name:digest(p) for p in sorted(out.iterdir())}}
    (out/"manifest.json").write_text(json.dumps(m,indent=2)+"\n")
if __name__=="__main__":main()
