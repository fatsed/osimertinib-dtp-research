"""Six publication candidates: checked quantitative evidence and exact synthetic illustration."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from fractions import Fraction as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle, FancyArrowPatch

import plot_publication_teal as v3
from plot_verified_replay import ROOT, DEFAULT_INPUT, checked_data
from rankcert.rational import rank_bounds

T,C,R=v3.TEAL,v3.CHARCOAL,v3.RUST
W=175/25.4
STYLE=v3.STYLE


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canvas(height):
    fig=plt.figure(figsize=(W,height/25.4))
    ax=fig.add_axes([0,0,1,1])
    ax.set(xlim=(0,100),ylim=(0,100))
    ax.axis("off")
    return fig,ax


def box(ax,x,y,w,h,title,detail,color=C,fill="white"):
    ax.add_patch(Rectangle((x,y),w,h,edgecolor=color,facecolor=fill,lw=.85))
    ax.text(x+w/2,y+h*.70,title,ha="center",va="center",fontsize=9,fontweight="bold",color=color)
    ax.text(x+w/2,y+h*.30,detail,ha="center",va="center",fontsize=8,linespacing=1.25)


def arrow(ax,a,b,color=C):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle="-|>",mutation_scale=9,lw=.8,color=color,shrinkA=0,shrinkB=0))


def framework():
    fig,ax=canvas(119)
    ax.text(3,97,"a   Source-only model preparation",weight="bold",fontsize=10,va="top")
    box(ax,3,77,28,14,"Source expression","Training profiles\nand labels")
    box(ax,36,77,28,14,"Freeze classifier","Ordered panel, weights\nand intercept")
    box(ax,69,77,28,14,"Source envelope","Known-negative\nreference score range")
    arrow(ax,(31,84),(36,84)); arrow(ax,(64,84),(69,84))
    ax.plot([3,97],[72,72],color="#E4E7EA",lw=.7)
    ax.text(3,69,"b   Conditional certification at evaluation",weight="bold",fontsize=10,va="top")
    box(ax,3,49,28,14,"Evaluation specimens","Observed order / ties\nMissing features")
    box(ax,36,49,28,14,"Exact rank extrema","Attained score bounds\n[L, U]",T,"#F2F7F7")
    box(ax,69,49,28,14,"Target references","Same frozen model\nKnown-negative profiles")
    arrow(ax,(31,56),(36,56))
    box(ax,36,27,28,14,"Decision certificate","If not infeasible:\npositive / negative / abstain",T,"#F2F7F7")
    box(ax,69,27,28,14,"Shared cutoff set","Intersect reference sets\nTie-aware gap test",T,"#F2F7F7")
    arrow(ax,(50,49),(50,41)); arrow(ax,(83,49),(83,41)); arrow(ax,(69,34),(64,34),T)
    ax.text(83,22,"Exact / outer-only / infeasible",ha="center",fontsize=8,color=C)
    box(ax,3,27,28,14,"Evaluation labels","For empirical BA only\nNot cutoff fitting")
    box(ax,36,5,28,14,"Conditional BA bounds","Sharp if exact nonempty;\nconservative if outer-only",T,"#F2F7F7")
    arrow(ax,(50,27),(50,19))
    ax.plot([17,17,36],[27,12,12],color=C,lw=.8)
    arrow(ax,(32,12),(36,12))
    ax.text(82.5,12,"Infeasible:\nno valid certificate",ha="center",va="center",color=R,fontsize=8)
    arrow(ax,(83,20),(83,17),R)
    # The fixed weights and envelope are shared inputs; no feedback from evaluation labels.
    return fig


def mechanism():
    fig,ax=canvas(102)
    ax.text(3,96,"a   Admissible completions of an incomplete specimen",fontsize=10,weight="bold",va="top")
    ax.text(3,86,"Observed order: A < B; C missing.  Weights (2, 0, 1); intercept 0.",fontsize=8.5)
    rows=[("C < A < B",(2,3,1),"5/3"),("C = A < B",(F(3,2),3,F(3,2)),"3/2"),
          ("A < C < B",(1,3,2),"4/3"),("A < B = C",(1,F(5,2),F(5,2)),"3/2"),
          ("A < B < C",(1,2,3),"5/3")]
    calc=[sum(w*r for w,r in zip((2,0,1),ranks))/F(3) for _,ranks,_ in rows]
    assert calc==[F(s) for _,_,s in rows]
    assert set(calc)==set(v3.theory.attainable([2,0,1],[0,1,None]))
    assert rank_bounds([2,0,1],[0,1,None])==(F(4,3),F(5,3))
    for x,s in [(4,"Completion"),(47,"Average ranks (A, B, C)"),(91,"Score")]:
        ax.text(x,76,s,fontsize=8,weight="bold",ha="right" if x==91 else "left")
    ax.plot([3,97],[73,73],color=C,lw=.7)
    for i,(name,ranks,s) in enumerate(rows):
        y=67-i*8
        if i==2: ax.add_patch(Rectangle((3,y-3.6),94,7.2,facecolor="#F2F7F7",edgecolor="none"))
        ax.text(4,y,name,va="center")
        ax.text(47,y,", ".join(str(v) for v in ranks),va="center")
        ax.text(91,y,s,ha="right",va="center",color=T)
    ax.text(3,27,"b   Attained score set versus pairwise relaxation",fontsize=10,weight="bold")
    # Score = sum weights plus signed pairwise differences / panel length.
    # Independent maximization of A-C and B-C comparisons is incompatible with A < B.
    # Direct pair decomposition: base sum(w)/p + observed contribution + max unknown terms.
    box_upper=F(3,3)+F(0+max(2,1)+max(0,1),3)
    assert box_upper==2
    def xpos(s): return 42+(float(s)-4/3)/(2-4/3)*50
    ax.plot([xpos(F(4,3)),xpos(F(2))],[15,15],color=C,ls="--",lw=1.2)
    ax.plot([xpos(F(4,3)),xpos(F(5,3))],[15,15],color=T,lw=2)
    for s in sorted(set(calc)):
        ax.plot(xpos(s),15,"o",color=T,ms=4)
        ax.text(xpos(s),10,str(s),ha="center",fontsize=8)
    ax.plot(xpos(F(2)),15,marker="s",mfc="white",mec=C,ms=4)
    ax.text(xpos(F(2)),10,"2",ha="center")
    ax.text(3,15,"Score",va="center")
    ax.text(xpos(F(5,3)),20,"Exact upper",ha="center",color=T,fontsize=8)
    ax.text(xpos(F(2)),20,"Box upper",ha="center",color=C,fontsize=8)
    ax.text(3,3,"Synthetic illustration; the dashed extension is not a set of attainable scores.",fontsize=7.5,color=C)
    return fig


def clean_titles(fig):
    for ax in fig.axes:
        if ax.get_title(loc="left"):
            ax.set_title("",loc="center")
            ax.set_title("",loc="right")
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
    for name in ("src/rankcert/rational.py","research/rank_completion/TIE_AWARE_PROOF_REVIEW_2026-12-10.md","docs/PUBLIC_API.md","tools/plot_publication_suite_v4.py"):
        inputs[name]=digest(ROOT/name)
    _,data=checked_data(DEFAULT_INPUT)
    fixed,shared=v3.scale.summarize(data)
    timing,rss=v3.scale.load_scale()
    (a,b),_=v3.theory.checked_inputs(ROOT)
    v3.pilot.PALETTE=(T,C)
    out=args.out
    out.mkdir(parents=True,exist_ok=False)
    with plt.style.context(STYLE):
        tasks=[("methodological_framework",framework),("rank_completion_mechanism",mechanism),
               ("matched_benchmark",lambda:v3.pilot.draw(fixed,shared)),
               ("shared_threshold_geometry",v3.geometry),
               ("mile_certification",lambda:clean_titles(v3.mile(a,b))),
               ("scalability_memory",lambda:clean_titles(v3.scalability(timing,rss)))]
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
