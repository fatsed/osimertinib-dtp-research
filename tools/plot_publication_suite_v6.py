"""V6 publication architecture. No new model, benchmark, or solver."""
import plot_publication_suite_v5 as v5
from plot_publication_suite_v5 import *
from matplotlib.lines import Line2D

def line(ax,l,u,y,color=T,ls="-",lw=2,marker="o"):
    ax.plot([float(l),float(u)],[y,y],color=color,ls=ls,lw=lw,marker=marker,ms=3.5,solid_capstyle="butt")

def framework():
    fig=plt.figure(figsize=(W,122/25.4),layout="constrained")
    gs=fig.add_gridspec(3,2,height_ratios=[.65,1,1.05])
    a=fig.add_subplot(gs[0,:]); a.axis("off")
    a.set_title("a   Frozen classifier and source envelope",loc="left",weight="bold")
    a.text(.02,.65,"Source training profiles",weight="bold",color=C)
    a.text(.02,.35,"Fixed ordered panel",color=C)
    a.annotate("",(.35,.51),(.28,.51),arrowprops=dict(arrowstyle="->",color=C))
    a.text(.37,.58,r"$f(x)=\beta+\frac{1}{p}\sum_j w_j r_j(x)$",fontsize=12)
    a.text(.37,.26,"Frozen weights and intercept",color=C)
    a.text(.76,.58,"Source envelope",weight="bold",color=C)
    a.text(.76,.26,r"$[a,b]$  (assumed)",fontsize=10)
    a=fig.add_subplot(gs[1,0]); a.set(xlim=(0,1),ylim=(0,1)); a.axis("off")
    a.set_title("b   Incomplete evaluation specimen",loc="left",weight="bold")
    for x,label in zip((.16,.50,.84),("A","B","C")):
        a.scatter(x,.82,s=155,facecolors="white" if label=="C" else T,edgecolors=C if label=="C" else T,marker="s",linewidth=.9)
        a.text(x,.82,"?" if label=="C" else label,color=C if label=="C" else "white",ha="center",va="center",weight="bold")
    a.text(.5,.63,"Observed A < B; C missing",ha="center")
    a.annotate("",(.5,.40),(.5,.55),arrowprops=dict(arrowstyle="->",color=C))
    a.scatter([.22,.5,.78],[.29]*3,color=T,s=23)
    a.text(.22,.12,r"$L_i$",ha="center"); a.text(.78,.12,r"$U_i$",ha="center")
    a.text(.5,.01,"Attained score extrema (schematic)",ha="center",color=C,fontsize=7.5)
    a=fig.add_subplot(gs[1,1]); a.set(xlim=(0,1),ylim=(0,1)); a.axis("off")
    a.set_title("c   Known-negative target references",loc="left",weight="bold")
    a.text(.02,.83,r"$T_r=\bigcup_{s\in S_r}[s-b,s-a]$",fontsize=11)
    line(a,.17,.77,.60); line(a,.34,.90,.41)
    a.text(.02,.60,r"$T_1$",va="center"); a.text(.02,.41,r"$T_2$",va="center")
    line(a,.34,.77,.22,lw=3.5)
    a.text(.02,.22,r"$T$",va="center"); a.text(.55,.04,r"$T=\bigcap_r T_r$",ha="center",fontsize=9)
    a=fig.add_subplot(gs[2,0]); a.set(xlim=(-.35,1),ylim=(0,1)); a.axis("off")
    a.set_title("d   Invariant decisions (rational contract)",loc="left",weight="bold")
    a.axvspan(.42,.60,ymin=.18,ymax=.86,color="#E4E7EA")
    a.text(.51,.92,"Cutoff set",ha="center",color=C,fontsize=7.5)
    for l,u,y,label in [(.09,.35,.72,"Negative"),(.29,.74,.49,"Abstain"),(.67,.94,.26,"Positive")]:
        line(a,l,u,y,color=T if label!="Abstain" else C)
        a.text(-.34,y,label,va="center",fontsize=8)
    a.text(.36,.02,r"$U_i\leq t_{\min}$  or  $L_i>t_{\max}$",ha="center",fontsize=8)
    a=fig.add_subplot(gs[2,1]); a.axis("off")
    a.set_title("e   Conditional balanced accuracy",loc="left",weight="bold")
    a.text(.02,.83,"Same extrema and common cutoff",color=C)
    a.text(.02,.67,"+ evaluation labels (BA only)",weight="bold")
    a.text(.02,.48,"Exact: sharp conditional BA extrema",color=T)
    a.text(.02,.32,"Outer-only: conservative, conditional bounds",color=C)
    a.text(.02,.16,"Empty outer intersection: infeasible",color=R)
    a.text(.02,.02,"No valid certificate if infeasible",color=R,fontsize=7.5)
    return fig

def mechanism():
    w=[2,0,1]; x=[0,1,None]
    orders=[(1,2,0),(0,1,0),(0,2,1),(0,1,1),(0,1,2)]
    def ranks(o): return [1+sum(t<v for t in o)+F(o.count(v)-1,2) for v in o]
    scores=[sum(a*b for a,b in zip(w,ranks(o)))/F(3) for o in orders]
    assert scores==[F(5,3),F(3,2),F(4,3),F(3,2),F(5,3)]
    assert set(scores)==set(v3.theory.attainable(w,x))
    assert rank_bounds(w,x)==(min(scores),max(scores))
    fig,axs=plt.subplots(2,1,figsize=(W,112/25.4),layout="constrained",gridspec_kw={"height_ratios":[1.35,1]})
    a=axs[0]; a.set_title("a   Five compatible weak orders; scores above each order",loc="left",weight="bold")
    a.set(xlim=(-.6,4.6),ylim=(.6,3.6),xticks=range(5),xticklabels=["C < A < B","C = A < B","A < C < B","A < B = C","A < B < C"],yticks=[1,2,3],ylabel="Average rank")
    for j,o in enumerate(orders):
        rr=ranks(o)
        for k,m in enumerate(("o","s","D")):
            a.scatter(j+(-.13,0,.13)[k],float(rr[k]),marker=m,s=35,facecolor=T if k==2 else "white",edgecolor=T if k==2 else C,zorder=3)
        a.text(j,3.34,str(scores[j]),ha="center",color=T,fontsize=8)
    a.grid(axis="y"); a.tick_params(axis="x",length=0)
    a.legend(handles=[Line2D([],[],marker=m,ls="none",mfc=T if k==2 else "white",mec=T if k==2 else C,label=label) for k,(m,label) in enumerate(zip(("o","s","D"),("A observed","B observed","C missing")))],loc="lower center",bbox_to_anchor=(.5,-.33),ncol=3)
    a=axs[1]; a.set_title("b   Pairwise maximization can violate the observed order",loc="left",weight="bold")
    a.set(xlim=(1.24,2.08),ylim=(-.35,2.45),yticks=[0,1,2],yticklabels=["Pairwise box","Attained scores","Exact extrema"],xticks=[4/3,1.5,5/3,2],xticklabels=["4/3","3/2","5/3","2"],xlabel="Normalized affine score")
    line(a,min(scores),max(scores),2)
    a.scatter([float(s) for s in sorted(set(scores))],[1]*3,s=25,color=T,zorder=3)
    lo=F(3,3)+F(min(2,1)+min(0,1),3); hi=F(3,3)+F(max(2,1)+max(0,1),3)
    assert (lo,hi)==(F(4,3),F(2))
    line(a,lo,hi,0,color=C,ls="--",marker=None)
    a.scatter([float(lo),float(hi)],[0,0],marker="s",s=22,facecolors="white",edgecolors=C,zorder=3)
    a.annotate("Requires C < A and B < C",xy=(2,0),xytext=(1.97,.58),ha="right",color=R,fontsize=8,arrowprops=dict(arrowstyle="->",color=R,lw=.7))
    a.spines["left"].set_visible(False); a.tick_params(axis="y",length=0)
    return fig

def geometry():
    S=v3.theory.attainable([1,0],[0,None])
    assert S==[F(1,2),F(3,4),F(1)]
    fig,axs=plt.subplots(2,1,figsize=(W,119/25.4),layout="constrained",gridspec_kw={"height_ratios":[1.15,1]})
    a=axs[0]; a.set_title("a   A midpoint tie bridges the strict-order gap",loc="left",weight="bold")
    a.set(xlim=(.19,1.07),ylim=(-.5,5.65),yticks=[0,1,2,3,4,5],yticklabels=["Outer hull, 1/10","Width 1/10","Union, width 1/4","Tie interval","Strict intervals","Attained scores"],xticks=[.25,.4,.5,.65,.75,.9,1],xlabel="Score / candidate cutoff")
    a.scatter([float(s) for s in S],[5]*3,color=T,s=23)
    a.text(.75,5.28,"Tie",ha="center",color=T,weight="bold")
    for s in (S[0],S[2]): line(a,s-F(1,4),s,4,color=C)
    line(a,S[1]-F(1,4),S[1],3)
    for s in S: line(a,s-F(1,4),s,2)
    for s in S: line(a,s-F(1,10),s,1)
    line(a,F(2,5),1,0,color=C,ls="--",marker=None)
    for x in (.5,.75): a.plot([x,x],[2,4],color=C,ls=":",lw=.7)
    a=axs[1]; a.set_title("b   A nonempty outer intersection can hide infeasibility",loc="left",weight="bold")
    s1=v3.theory.attainable([-2,-2,-1],[0,0,None]);s2=v3.theory.attainable([-2,-2,-1],[0,1,0])
    assert not set(s1)&set(s2) and min(s1)<s2[0]<max(s1)
    a.set(xlim=(-3.76,-2.94),ylim=(-.6,3.6),yticks=[0,1,2,3],yticklabels=["Outer intersection","Reference 2","Reference 1 hull","Reference 1"],xticks=[-11/3,-3.5,-10/3,-3],xticklabels=["−11/3","−7/2","−10/3","−3"],xlabel="Candidate cutoff (point envelope)")
    a.scatter([float(s) for s in s1],[3]*len(s1),color=T,s=23)
    line(a,min(s1),max(s1),2,color=C,ls="--",marker=None)
    a.scatter([float(s2[0])],[1],color=T,s=23)
    a.scatter([float(s2[0])],[0],marker="x",color=R,s=32)
    a.plot([float(s2[0])]*2,[0,2],color=R,ls=":",lw=.8)
    a.text(float(s2[0])+.03,0,"Exact intersection is empty",va="center",color=R,fontsize=8)
    for a in axs: a.spines["left"].set_visible(False); a.tick_params(axis="y",length=0)
    return fig

def benchmark(fixed,shared):
    fig,axs=plt.subplots(2,3,figsize=(W,108/25.4),layout="constrained")
    for i,dataset in enumerate(("Osimertinib","Khan")):
        for j,(rows,methods,key,title) in enumerate(((fixed,("Exact","Box"),"coverage","Fixed-zero coverage"),(shared,("Shared","Independent"),"mean_width","Conditional BA width"),(shared,("Shared",),"invariant","Shared coverage"))):
            a=axs[i,j]; a.set_title(chr(97+3*i+j)+"   "+title,loc="left",weight="bold",fontsize=8.5)
            for m,col,marker,ls in zip(methods,(T,C),("o","s"),("-","--")):
                sub=sorted([z for z in rows if z["dataset"]==dataset and z["method"]==m],key=lambda z:z["missing"])
                yy=[100*(z["invariant_accepted"]/z["evaluation_cases"] if key=="invariant" else z[key]) for z in sub]
                a.plot([z["missing"] for z in sub],yy,color=col,marker=marker,ls=ls,mfc="white",label=m,clip_on=False)
            a.set(xlim=(-1,31),ylim=(-3,103),xticks=[0,7,10,20,30],yticks=[0,50,100])
            a.grid(axis="y"); a.tick_params(axis="x",labelsize=7)
            if j==0: a.set_ylabel(dataset+"\nCertified cases (%)")
            if j==1: a.set_ylabel("Width (pp)")
            if j==2: a.set_ylabel("Invariant cases (%)")
            if i==0 and j<2: a.legend(loc="best",fontsize=7)
            if i==1: a.set_xlabel("Missing genes / 100")
    return fig

def mile(a,b):
    fig=v5.clean_titles(v3.mile(a,b))
    fig.set_size_inches(W,133/25.4)
    fig.subplots_adjust(bottom=.25,top=.94,hspace=.57)
    fig.text(.11,.13,"e   Source-full panel: 55 of 100 features absent",weight="bold",fontsize=9,color=R)
    fig.text(.11,.075,"All three models: zero fixed/shared coverage; conditional BA [0, 1].",fontsize=8)
    fig.text(.11,.035,"Selective error undefined; separate platform-missingness regime.",fontsize=7.5,color=C)
    return fig

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    font=font_manager.findfont(font_manager.FontProperties(family="Liberation Sans"),fallback_to_default=False)
    prior=ROOT/"results/publication_candidates/2026-12-11-teal-v3/manifest.json"
    previous=json.loads(prior.read_text())
    inputs=dict(previous["source_sha256"])
    for name,h in inputs.items():
        assert digest(ROOT/name)==h,name
    inputs[str(prior.relative_to(ROOT))]=digest(prior)
    for name in ("src/rankcert/rational.py","research/rank_completion/TIE_AWARE_PROOF_REVIEW_2026-12-10.md","docs/PUBLIC_API.md","tools/plot_publication_suite_v6.py"):
        inputs[name]=digest(ROOT/name)
    inputs["tools/plot_publication_suite_v5.py"]=digest(ROOT/"tools/plot_publication_suite_v5.py")
    inputs["research/independent_benchmarks/MILE_AFFINE_RESULTS.md"]=digest(ROOT/"research/independent_benchmarks/MILE_AFFINE_RESULTS.md")
    inputs["docs/FIGURE_SUITE_V6.md"]=digest(ROOT/"docs/FIGURE_SUITE_V6.md")
    _,data=checked_data(DEFAULT_INPUT)
    fixed,shared=v3.scale.summarize(data)
    timing,rss=v3.scale.load_scale()
    (a,b),_=v3.theory.checked_inputs(ROOT)
    v3.pilot.PALETTE=(T,C)
    out=args.out
    out.mkdir(parents=True,exist_ok=False)
    with plt.style.context(STYLE):
        tasks=[("methodological_framework",framework),("rank_completion_mechanism",mechanism),
               ("matched_benchmark",lambda:benchmark(fixed,shared)),
               ("shared_threshold_geometry",geometry),
               ("mile_certification",lambda:mile(a,b)),
               ("scalability_memory",lambda:v5.clean_titles(v3.scalability(timing,rss)))]
        for stem,make in tasks:
            fig=make()
            fig.canvas.draw()
            for ax in fig.axes:
                titles=[ax.get_title(loc=loc) for loc in ("left","center","right")]
                assert sum(bool(x) for x in titles)<=1,(stem,titles)
            for ext in ("pdf","svg","png"):
                fig.savefig(out/f"{stem}.{ext}",dpi=600)
            plt.close(fig)
    m={"status":"visual_candidates_not_manuscript_freeze","font_family":"Liberation Sans",
       "font_sha256":digest(Path(font)),"matplotlib":matplotlib.__version__,
       "font_package":subprocess.check_output(["dpkg-query","-W","fonts-liberation"],text=True).strip(),
       "dpi":600,"source_sha256":inputs,"outputs":{f.name:digest(f) for f in sorted(out.iterdir())}}
    (out/"manifest.json").write_text(json.dumps(m,indent=2)+"\n")


if __name__=="__main__":
    main()
