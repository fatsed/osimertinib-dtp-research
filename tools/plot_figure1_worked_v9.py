"""Figure 1: a single worked example from partial ranks to cohort certificates."""
import argparse, hashlib, json
from pathlib import Path
from fractions import Fraction as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from rankcert.rational import rank_bounds, certify_cohort, balanced_accuracy_bounds
from plot_publication_candidate import attainable

ROOT=Path(__file__).resolve().parents[1]
T,C,R,G,I="#2C6E6F","#5E646B","#A65A3A","#E4E7EA","#25292D"
W,H=175,112
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def title(a,letter,label):
    a.set_title(letter+"   "+label,loc="left",fontweight="bold",fontsize=9,pad=6)
def interval(a,l,u,y,col=T,lw=1.7,marker="o"):
    a.plot([float(l),float(u)],[y,y],color=col,lw=lw,marker=marker,ms=3.2,solid_capstyle="butt")
def figure():
    w=[2,0,1]; x=[0,1,None]; refs=[x,[0,1,2]]
    env=(F(0),F(1,3)); specimens=[[0,2,1],x,[2,0,1]]; labels=[0,1,1]
    S=attainable(w,x);assert S==[F(4,3),F(3,2),F(5,3)]
    s2=attainable(w,refs[1]);assert s2==[F(5,3)]
    z=certify_cohort(w,0,refs,env,specimens,labels)
    assert z["status"]=="exact" and z["cutoff"]==(F(4,3),F(5,3))
    assert z["decisions"]==[-1,0,1] and z["ba_bounds"]==(F(3,4),F(1))
    assert z["specimen_bounds"]==[(F(4,3),F(4,3)),(F(4,3),F(5,3)),(F(8,3),F(8,3))]
    assert balanced_accuracy_bounds(labels,z["specimen_bounds"],(F(4,3),F(4,3)))==(F(3,4),F(1))
    assert balanced_accuracy_bounds(labels,z["specimen_bounds"],(F(5,3),F(5,3)))==(F(3,4),F(3,4))
    fig=plt.figure(figsize=(W/25.4,H/25.4))
    fig.text(.045,.955,"Frozen classifier",weight="bold",fontsize=8.5)
    fig.text(.245,.955,r"$f(x)=(2r_A+r_C)/3$",fontsize=10)
    fig.text(.62,.955,"Source envelope",weight="bold",fontsize=8.5)
    fig.text(.84,.955,r"$[0,1/3]$",fontsize=10)
    fig.text(.045,.913,"Synthetic worked example; average ranks, independently selectable completions.",color=C,fontsize=7.5)
    fig.add_artist(Line2D([.045,.955],[.885,.885],transform=fig.transFigure,color=G,lw=.8))
    # a: compact exact weak-order matrix; color encodes missing gene identity, never expression magnitude.
    a=fig.add_axes([.055,.53,.43,.29]);title(a,"a","Complete the partial ranks")
    a.set(xlim=(-.55,5.1),ylim=(-.6,5.65));a.axis("off")
    a.text(-.48,5.23,r"$A<B$; $C$ missing",color=C,fontsize=8)
    for j,l in enumerate(("A","B","C")):a.text(j+.15,4.62,l,ha="center",weight="bold",color=T if j==2 else C)
    a.text(4.12,4.62,"Score",ha="center",weight="bold",color=C)
    orders=[(1,2,0),(0,1,0),(0,2,1),(0,1,1),(0,1,2)]
    for i,o in enumerate(orders):
        y=3.95-i
        rr=[1+sum(t<v for t in o)+F(o.count(v)-1,2) for v in o]
        score=sum(F(wj)*rj for wj,rj in zip(w,rr))/3
        assert score in S
        if i in (1,3):a.add_patch(Rectangle((-.44,y-.38),5.25,.76,facecolor=G,edgecolor="none",alpha=.45))
        for j,v in enumerate(rr):
            a.text(j+.15,y,str(v),ha="center",va="center",color=T if j==2 else I,weight="bold" if j==2 else "normal")
        a.text(4.12,y,str(score),ha="center",va="center",color=T,weight="bold")
    a.plot([3.26,3.26],[-.42,4.95],color=G,lw=.8)
    # b: actual reference sets for the same classifier and envelope.
    b=fig.add_axes([.65,.53,.30,.29]);title(b,"b","Intersect reference cutoff sets")
    b.set(xlim=(.94,1.73),ylim=(-.55,4.65),yticks=[0,1.5,3.1],yticklabels=[r"$T$",r"$T_2$",r"$T_1$"],
          xticks=[1,4/3,1.5,5/3],xticklabels=["1","4/3","3/2","5/3"],xlabel="Candidate cutoff")
    for k,s in enumerate(S):interval(b,s-env[1],s-env[0],2.7+.4*k,C,1.15)
    interval(b,s2[0]-env[1],s2[0],1.5,C)
    interval(b,*z["cutoff"],0,T,2.9)
    b.axvspan(4/3,5/3,color=G,alpha=.55,zorder=0)
    b.text(1.335,4.3,r"$T=\bigcap_r T_r$",color=T,fontsize=9)
    b.spines["left"].set_visible(False);b.tick_params(axis="y",length=0)
    # c: actual specimen score intervals, not schematic positions.
    c=fig.add_axes([.18,.13,.34,.235]);title(c,"c","Certify invariant decisions")
    c.set(xlim=(1.22,2.78),ylim=(-.55,2.55),yticks=[2,1,0],yticklabels=["Negative","Abstain","Positive"],
          xticks=[4/3,5/3,8/3],xticklabels=["4/3","5/3","8/3"],xlabel="Affine score")
    c.axvspan(4/3,5/3,color=G,zorder=0)
    for y,(l,u),col in zip([2,1,0],z["specimen_bounds"],[T,C,T]):interval(c,l,u,y,col)
    c.spines["left"].set_visible(False);c.tick_params(axis="y",length=0)
    c.text(1.5,2.36,"Cutoff",fontsize=7,ha="center",color=C)
    # d: conditional BA functions, including the strict boundary at max cutoff.
    d=fig.add_axes([.67,.13,.28,.235]);title(d,"d","Bound balanced accuracy")
    d.set(xlim=(1.29,1.71),ylim=(.68,1.08),xticks=[4/3,5/3],xticklabels=["4/3","5/3"],yticks=[.75,1],yticklabels=["0.75","1.00"],xlabel="Shared cutoff",ylabel="BA")
    d.axvspan(4/3,5/3,color=G,alpha=.6,zorder=0)
    d.fill_between([4/3,5/3],[.75,.75],[1,1],color=T,alpha=.15)
    d.plot([4/3,5/3],[.75,.75],color=T,lw=1.8)
    d.plot([4/3,5/3],[1,1],color=T,lw=1.8)
    d.plot(4/3,1,"o",color=T,ms=3.5)
    d.plot(5/3,1,"o",mfc="white",mec=T,ms=4)
    d.plot([4/3,5/3],[.75,.75],"o",color=T,ms=3.5)
    d.text(1.50,.865,r"$[3/4,1]$",ha="center",color=T,weight="bold")
    fig.text(.045,.025,"Exact example. Evaluation labels enter BA only; outer-only bounds remain conditional on feasibility.",fontsize=7.4,color=C)
    return fig,z

def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);args=p.parse_args()
    font=font_manager.findfont(font_manager.FontProperties(family="Liberation Sans"),fallback_to_default=False)
    args.out.mkdir(parents=True,exist_ok=False)
    with plt.rc_context({"font.family":"Liberation Sans","font.size":8,"text.color":I,
                         "axes.labelsize":8,"axes.labelcolor":I,"axes.edgecolor":C,"axes.linewidth":.6,
                         "axes.spines.top":False,"axes.spines.right":False,"xtick.labelsize":7.5,
                         "ytick.labelsize":7.5,"xtick.color":C,"ytick.color":C,"xtick.major.size":2.5,
                         "ytick.major.size":2.5,"pdf.fonttype":42,"svg.fonttype":"none",
                         "figure.facecolor":"white","savefig.facecolor":"white"}):
        fig,z=figure();fig.canvas.draw()
        for ext in ("png","svg","pdf"):fig.savefig(args.out/f"methodological_framework.{ext}",dpi=600)
        plt.close(fig)
    files=[Path(__file__).resolve(),ROOT/"src/rankcert/rational.py",ROOT/"tools/plot_publication_candidate.py",ROOT/"docs/FIGURE1_WORKED_EXAMPLE.md"]
    m={"status":"author_review_candidate","width_mm":W,"height_mm":H,"dpi":600,"font":"Liberation Sans",
       "font_sha256":sha(Path(font)),"matplotlib":matplotlib.__version__,"source_sha256":{str(f.relative_to(ROOT)):sha(f) for f in files},
       "outputs":{f.name:sha(f) for f in sorted(args.out.iterdir())}}
    (args.out/"manifest.json").write_text(json.dumps(m,indent=2)+"\n")
if __name__=="__main__":main()
