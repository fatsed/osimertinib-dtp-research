"""V7 benchmark pilot: paired coverage and conditional BA endpoint geometry.
Uses the checksum-locked public aggregate exports, never refits or simulates.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D

ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT/"results/publication_candidates/2026-12-11-benchmarks"
T,C,R,G="#2C6E6F","#5E646B","#A65A3A","#E4E7EA"
LOCK={"fixed_cutoff.csv":"b20e4e5e3ed121652014c19bf9837889393f9dfc33a0b35cb5816b162f725deb",
      "shared_cutoff.csv":"f2027d3ff96837b0426f234f312b4403c81d9edf1bd0c2467958e97e3fccbd92"}

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def load():
    result=[]
    for name,h in LOCK.items():
        assert sha(OLD/name)==h, name
        with (OLD/name).open(newline="") as f:
            rows=list(csv.DictReader(f))
        assert len(rows)==16
        index={(z["dataset"],int(z["missing"]),z["method"]):z for z in rows}
        assert len(index)==16
        result.append(index)
    return result

def figure(fixed,shared):
    fig=plt.figure(figsize=(175/25.4,103/25.4))
    # All coordinates refer to the final 175 mm canvas; no auto-tight resizing.
    y0,h=.16,.65
    axes=[fig.add_axes([x,y0,w,h]) for x,w in ((.025,.104),(.145,.292),(.485,.292),(.827,.148))]
    lab,a,b,c=axes
    rows=[("Osimertinib",0,8),("Osimertinib",7,7),("Osimertinib",10,6),
          ("Osimertinib",20,5),("Osimertinib",30,4),
          ("Khan",7,2),("Khan",10,1),("Khan",20,0),("Khan",30,-1)]
    for ax in axes:
        ax.set_ylim(-1.65,9.65)
        ax.set_yticks([])
        for sp in ax.spines.values(): sp.set_visible(False)
        ax.tick_params(axis="both",length=0,pad=3)
        ax.axhline(3,color=G,lw=.7,zorder=0)
    lab.set_xlim(0,1);lab.axis("off")
    lab.text(0,9.18,"Osimertinib",weight="bold",fontsize=8.5,va="center")
    lab.text(0,2.95,"Khan",weight="bold",fontsize=8.5,va="bottom",
             bbox=dict(facecolor="white",edgecolor="none",pad=.3))
    for d,k,y in rows:
        lab.text(.40,y,str(k),ha="center",va="center",fontsize=8,color=C)
    lab.text(.40,8.63,"k",ha="center",va="center",fontsize=7.5,color=C)
    for ax in (a,b,c):
        ax.set_xlim(-4,104);ax.set_xticks([0,25,50,75,100] if ax is not c else [0,50,100])
        for tick in ax.get_xticks():
            ax.axvline(tick,color=G,lw=.5,zorder=0)
        ax.spines["bottom"].set_visible(True)
        ax.spines["bottom"].set_color(C)
        ax.spines["bottom"].set_linewidth(.55)
    for ax,title,sub in ((a,"a  Fixed-zero coverage","Certified cases (%)"),
                         (b,"b  Conditional BA bounds","Mean endpoints (%)"),
                         (c,"c  Shared calls","Invariant (%)")):
        x=ax.get_position().x0
        fig.text(x,.925,title,fontsize=9,weight="bold",ha="left")
        fig.text(x,.086,sub,fontsize=8,ha="left",color=C)
    for d,k,y in rows:
        e=fixed.get((d,k,"Exact"));q=fixed.get((d,k,"Box"))
        if e is None:
            assert q is None
            a.text(50,y,"not evaluated",ha="center",va="center",fontsize=7.2,color=C)
        else:
            n=int(e["cases"]);assert n==int(q["cases"])
            ex=100*int(e["accepted"])/n; bx=100*int(q["accepted"])/n
            assert ex>=bx
            a.plot([bx,ex],[y,y],color=T,lw=1.3,zorder=2,solid_capstyle="round")
            a.plot(bx,y,marker="s",ms=4.9,mfc="white",mec=C,mew=.85,ls="none",zorder=3)
            a.plot(ex,y,marker="o",ms=3.3,mfc=T,mec=T,ls="none",zorder=4)
            if ex==0:
                a.text(5,y,"0",va="center",fontsize=7.5,color=R)
        s=shared.get((d,k,"Shared"));i=shared.get((d,k,"Independent"))
        if s is None:
            assert i is None
            b.text(50,y,"not evaluated",ha="center",va="center",fontsize=7.2,color=C)
            c.text(50,y,"—",ha="center",va="center",color=C)
        else:
            for z,col,yy,ls,m in ((i,C,y+.16,"--","s"),(s,T,y-.16,"-","o")):
                l,u=100*float(z["mean_lower"]),100*float(z["mean_upper"])
                assert 0<=l<=u<=100
                b.plot([l,u],[yy,yy],color=col,lw=1.2,ls=ls,marker=m,ms=2.8,
                       mfc="white" if z is i else T,mew=.65,zorder=3,solid_capstyle="butt")
            assert int(s["evaluation_cases"])==int(i["evaluation_cases"])
            v=100*int(s["invariant_accepted"])/int(s["evaluation_cases"])
            c.plot([0,v],[y,y],color=T,lw=1.4,zorder=2)
            c.plot(v,y,marker="o",ms=3.3,mfc=R if v==0 else T,mec=R if v==0 else T,ls="none",zorder=3)
            # Values are outside the marker where space permits; zero explicitly marked.
            c.annotate(f"{v:.1f}" if v else "0",(v,y),xytext=(3 if v<75 else -4,0),
                       textcoords="offset points",ha="left" if v<75 else "right",
                       va="center",fontsize=7.2,color=R if v==0 else C)
    def key(ax,x,y,lab1,lab2):
        handles=[Line2D([],[],marker="o",mfc=T,mec=T,color=T,lw=1.2,ms=3.5,label=lab1),
                 Line2D([],[],marker="s",mfc="white",mec=C,color=C,ls="--",lw=1.0,ms=3.8,label=lab2)]
        fig.legend(handles=handles,loc="center left",bbox_to_anchor=(x,y),ncol=2,
                   frameon=False,fontsize=7.3,handlelength=1.5,handletextpad=.45,columnspacing=.9,
                   borderaxespad=0)
    key(a,.145,.864,"Exact","Box")
    key(b,.485,.864,"Shared","Independent")
    fig.text(.025,.021,"k: missing genes out of 100.  Endpoints are conditional BA bounds, not confidence intervals.",
             fontsize=7.4,color=C)
    return fig

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    font=font_manager.findfont(font_manager.FontProperties(family="Liberation Sans"),fallback_to_default=False)
    fixed,shared=load()
    args.out.mkdir(parents=True,exist_ok=False)
    with plt.rc_context({"font.family":"Liberation Sans","font.size":8,"xtick.labelsize":7.4,
                         "text.color":"#25292D","xtick.color":C,"axes.facecolor":"white",
                         "figure.facecolor":"white","savefig.facecolor":"white","pdf.fonttype":42,
                         "svg.fonttype":"none"}):
        fig=figure(fixed,shared)
        fig.canvas.draw()
        for ext in ("pdf","svg","png"):
            fig.savefig(args.out/("paired_benchmark."+ext),dpi=600)
        plt.close(fig)
    paths=[OLD/name for name in LOCK]+[OLD/"manifest.json",Path(__file__).resolve(),ROOT/"docs/FIGURE_PILOT_V7.md"]
    m={"status":"unapproved_single_figure_pilot","width_mm":175,"height_mm":103,"dpi":600,
       "font":"Liberation Sans","font_sha256":sha(Path(font)),"matplotlib":matplotlib.__version__,
       "source_sha256":{str(p.relative_to(ROOT)):sha(p) for p in paths},
       "outputs":{p.name:sha(p) for p in sorted(args.out.iterdir())}}
    (args.out/"manifest.json").write_text(json.dumps(m,indent=2)+"\n")
if __name__=="__main__":
    main()
