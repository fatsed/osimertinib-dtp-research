"""Consistent publication candidate exports, using only verified archived evidence."""
import argparse
import hashlib
import json
import subprocess
from fractions import Fraction as F
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MultipleLocator

import plot_typography_pilot as pilot
import plot_publication_candidate as theory
import plot_benchmark_scale as scale
from plot_verified_replay import checked_data, DEFAULT_INPUT, ROOT

TEAL, CHARCOAL, RUST = "#2C6E6F", "#5E646B", "#A65A3A"
STYLE = ROOT / "tools/publication_v2.mplstyle"
WIDTH = 175/25.4


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def geometry():
    s = theory.attainable([1,0],[0,None])
    assert s == [F(1,2),F(3,4),F(1)]
    fig, axes = plt.subplots(2,1,figsize=(WIDTH,105/25.4))
    fig.subplots_adjust(left=.32,right=.97,bottom=.12,top=.91,hspace=.63)
    ax=axes[0]
    ax.set_title("a   Tie-aware connectivity",loc="left",fontweight="bold")
    for value,label in zip(s,("1/2","3/4 (tie)","1")):
        ax.plot(float(value),3,"o",color=TEAL,ms=4)
        ax.annotate(label,(float(value),3),xytext=(0,6),textcoords="offset points",ha="center")
    for width,y in ((F(1,4),2),(F(1,10),1)):
        theory.segments(ax,[(v-width,v) for v in s],y,TEAL)
    ax.plot([.4,1],[0,0],"--",color=CHARCOAL,lw=1.3)
    ax.set(yticks=[0,1,2,3],yticklabels=["Outer hull (width 1/10)","Disconnected (width 1/10)",
        "Connected (width 1/4)","Attainable scores"],xlim=(.19,1.06),ylim=(-.4,3.65),
        xticks=[.25,.4,.5,.65,.75,.9,1],xlabel="Score / candidate cutoff")
    ax=axes[1]
    ax.set_title("b   Outer intersection does not imply feasibility",loc="left",fontweight="bold")
    s1=theory.attainable([-2,-2,-1],[0,0,None])
    s2=theory.attainable([-2,-2,-1],[0,1,0])
    assert not set(s1)&set(s2) and min(s1)<s2[0]<max(s1)
    theory.segments(ax,[(v,v) for v in s1],3,TEAL)
    ax.plot([float(min(s1)),float(max(s1))],[2,2],"--",color=CHARCOAL)
    theory.segments(ax,[(v,v) for v in s2],1,TEAL)
    ax.axvline(float(s2[0]),color=RUST,ls=":",lw=1.2)
    ax.annotate("Empty exact intersection",(float(s2[0]),.5),
                xytext=(12,-6),textcoords="offset points",color=RUST,ha="left",va="center")
    ax.set(yticks=[1,2,3],yticklabels=["Reference 2: feasible","Reference 1: outer hull","Reference 1: feasible"],
           xlim=(-3.76,-2.94),ylim=(.12,3.5),xticks=[-11/3,-3.5,-10/3,-3],
           xticklabels=["−11/3","−7/2","−10/3","−3"],xlabel="Candidate cutoff (point envelope)")
    for ax in axes:
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y",length=0)
    return fig


def mile(a,b):
    c=a["counts"]
    assert c["n"]==672*c["scenarios"] and c["exact"]-c["box"]==c["extra"]
    assert sum(b["holdout"].values())==640
    rows=sorted((r for r in b["results"] if r["reference_size"].isdigit()),key=lambda r:int(r["reference_size"]))
    sizes=[int(r["reference_size"]) for r in rows]
    original=next(r for r in b["results"] if r["reference_size"]=="original2")
    fig,ax=plt.subplots(2,2,figsize=(WIDTH,112/25.4))
    fig.subplots_adjust(left=.11,right=.97,bottom=.12,top=.90,hspace=.63,wspace=.37)
    for axis,title,values,limit,places,label in (
        (ax[0,0],"a   Fixed-zero coverage",[c["exact"]/c["n"],c["box"]/c["n"]],1,1,"Certified cases (%)"),
        (ax[0,1],"b   Selective error",[c["exact_wrong"]/c["exact"],c["box_wrong"]/c["box"]],.014,2,"Wrong among certified (%)")):
        bars=axis.bar(["Exact","Box"],[100*v for v in values],color=[TEAL,"white"],edgecolor=[TEAL,CHARCOAL],width=.50,linewidth=1)
        bars[1].set_hatch("///")
        for bar,v in zip(bars,values):
            axis.text(bar.get_x()+bar.get_width()/2,100*(v+limit*.025),f"{v:.{places}%}",ha="center")
        axis.set(title=title,ylabel=label,ylim=(0,100*limit))
        axis.set_title(title,loc="left")
        axis.yaxis.set_major_locator(MultipleLocator(.4 if places==2 else 25))
    axis=ax[1,0]
    axis.plot(sizes,[100*r["coverage"] for r in rows],color=TEAL,marker="o",mfc="white",label="Nested selections")
    axis.plot(2,100*original["coverage"],marker="D",color=CHARCOAL,ls="none",label="Original pair")
    axis.set(title="c   Shared decision coverage",ylabel="Invariant cases (%)",ylim=(0,30))
    axis.set_title("c   Shared decision coverage",loc="left")
    axis.legend(loc="upper left")
    axis=ax[1,1]
    for name,key,col,marker,ls in (("Shared","mean_ba_width",TEAL,"o","-"),("Independent","mean_independent_ba_width",CHARCOAL,"s","--")):
        axis.plot(sizes,[100*r[key] for r in rows],marker=marker,color=col,ls=ls,mfc="white",label=name)
        axis.plot(2,100*original[key],marker="D",color=col,mfc="white",ls="none")
    axis.set(ylabel="Mean BA width (pp)",ylim=(0,105))
    axis.set_title("d   Conditional BA width",loc="left")
    axis.legend(loc="lower left")
    for axis in ax[1]:
        axis.set_xscale("log",base=2)
        axis.set(xticks=sizes,xticklabels=[str(n) for n in sizes],xlabel="Known-negative references")
    for axis in ax.flat:
        axis.grid(axis="y")
    return fig


def scalability(timing,rss):
    # Different implementations of exact extrema are not separate learned models.
    scale.METHODS={
        "hull":("Hull (float)",TEAL,"o","-"),
        "chain":("Chain (float)","#648F8B","v","--"),
        "dp":("DP (float)","#858B91","x",":"),
        "box":("Box (float)",CHARCOAL,"s","--"),
        "rational":("Fraction","#193F42","D","-"),
        "integer":("Scaled integer","#4C7772","^","-."),
    }
    fig=scale.scale_figure(timing,rss)
    fig.set_size_inches(WIDTH,92/25.4)
    for ax,title,ylabel in zip(fig.axes,("a   Runtime","b   Incremental memory"),
            ("Median runtime (ms)","Maximum RSS increase (MiB)")):
        ax.set_title(title,loc="left")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y",which="major")
        for line in ax.lines:
            line.set_markerfacecolor("white")
            line.set_markeredgewidth(.9)
    return fig


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    font=font_manager.findfont(font_manager.FontProperties(family="Liberation Sans"),fallback_to_default=False)
    assert font_manager.FontProperties(fname=font).get_name()=="Liberation Sans"
    meta,data=checked_data(DEFAULT_INPUT)
    fixed,shared=scale.summarize(data)
    timing,rss=scale.load_scale()
    (a,b),mile_inputs=theory.checked_inputs(ROOT)
    pilot.PALETTE=(TEAL,CHARCOAL)
    # The prior plotting modules and exports are not edited; these overrides are local.
    inputs={str((DEFAULT_INPUT/k).relative_to(ROOT)):meta["sha256"][k] for k in
            ["source/solvers.json","source/shared.json","target/external_alias.json","khan/khan.json"]+
            [f"{m}/verification.json" for m in ("core","source","target","khan")]}
    for path in list(scale.SCALE)+list(mile_inputs)+[
        str((DEFAULT_INPUT/"provenance.json").relative_to(ROOT)),
        "tools/publication_v2.mplstyle","tools/plot_typography_pilot.py",
        "tools/plot_publication_candidate.py","tools/plot_benchmark_scale.py",
        "tools/plot_verified_replay.py","tools/plot_publication_teal.py"]:
        inputs[path]=sha(ROOT/path)
    out=args.out
    out.mkdir(parents=True,exist_ok=False)
    with plt.style.context(STYLE):
        tasks=[("matched_benchmark",lambda:pilot.draw(fixed,shared)),
               ("shared_threshold_geometry",geometry),
               ("mile_certification",lambda:mile(a,b)),
               ("scalability_memory",lambda:scalability(timing,rss))]
        for stem,build in tasks:
            fig=build()
            for ext in ("pdf","svg","png"):
                fig.savefig(out/f"{stem}.{ext}",dpi=600)
            plt.close(fig)
    manifest={"status":"palette_approved_visual_candidates_not_manuscript_freeze",
              "palette":{"exact_shared":TEAL,"baseline":CHARCOAL,"failure":RUST},
              "font_family":"Liberation Sans","font_sha256":sha(Path(font)),
              "font_package":subprocess.check_output(["dpkg-query","-W","fonts-liberation"],text=True).strip(),
              "matplotlib":matplotlib.__version__,"dpi":600,"source_sha256":inputs,
              "outputs":{p.name:sha(p) for p in sorted(out.iterdir())}}
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")


if __name__=="__main__":
    main()
