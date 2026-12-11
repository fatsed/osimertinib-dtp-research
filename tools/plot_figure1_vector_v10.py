"""V10 Figure 1: vector diagram of a verified rank-completion example."""
import argparse, hashlib, json
from pathlib import Path
from fractions import Fraction as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, Circle, Rectangle
from matplotlib.lines import Line2D
from rankcert.rational import rank_bounds, certify_cohort, balanced_accuracy_bounds
from plot_publication_candidate import attainable

ROOT=Path(__file__).resolve().parents[1]
W,H=175,123
T,C,R,G,I="#2C6E6F","#5E646B","#A65A3A","#E4E7EA","#25292D"
B,O="#597C9B","#B49A62" # observed gene A / B; not method or failure colors
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def panel(fig,rect,letter,name,lim=(0,1,0,1)):
    ax=fig.add_axes(rect);ax.set(xlim=lim[:2],ylim=lim[2:]);ax.axis("off")
    ax.text(0,1.07,letter,transform=ax.transAxes,fontsize=11,weight="bold",va="bottom")
    ax.text(.085,1.07,name,transform=ax.transAxes,fontsize=9,weight="bold",va="bottom")
    return ax
def arrow(ax,x,y,u,v,color=C):
    ax.add_patch(FancyArrowPatch((x,y),(u,v),arrowstyle="-|>",mutation_scale=9,lw=.8,color=color))
def node(ax,x,y,g,size=90):
    col={"A":B,"B":O,"C":T}[g];m={"A":"o","B":"s","C":"D"}[g]
    ax.scatter(x,y,s=size,marker=m,c=col,edgecolors="white",linewidths=.65,zorder=4)
def seg(ax,l,u,y,col=T,lw=1.8):
    ax.plot([l,u],[y,y],color=col,lw=lw,solid_capstyle="butt",zorder=3)
    ax.scatter([l,u],[y,y],s=11,c=col,zorder=4)
def figure():
    w=[2,0,1]; x=[0,1,None]; refs=[x,[0,1,2]]; env=(F(0),F(1,3))
    specimens=[[0,2,1],x,[2,0,1]]; labels=[0,1,1]
    s=attainable(w,x); z=certify_cohort(w,0,refs,env,specimens,labels)
    assert s==[F(4,3),F(3,2),F(5,3)]
    assert z["status"]=="exact" and z["cutoff"]==(F(4,3),F(5,3))
    assert z["decisions"]==[-1,0,1] and z["ba_bounds"]==(F(3,4),F(1))
    assert z["specimen_bounds"]==[(F(4,3),F(4,3)),(F(4,3),F(5,3)),(F(8,3),F(8,3))]
    assert balanced_accuracy_bounds(labels,z["specimen_bounds"],(F(5,3),F(5,3)))==(F(3,4),F(3,4))
    orders=[(1,2,0),(0,1,0),(0,2,1),(0,1,1),(0,1,2)]
    ranks=[[1+sum(t<v for t in o)+F(o.count(v)-1,2) for v in o] for o in orders]
    scores=[sum(F(k)*v for k,v in zip(w,rr))/3 for rr in ranks]
    assert scores==[F(5,3),F(3,2),F(4,3),F(3,2),F(5,3)]
    fig=plt.figure(figsize=(W/25.4,H/25.4))
    # Main diagram: compact data-to-rank state graph with a separate score projection.
    a=panel(fig,[.055,.565,.89,.34],"a","Rank-completion state space")
    a.text(.025,.94,"Observed order",color=C,fontsize=7.6)
    node(a,.065,.79,"A");node(a,.21,.79,"B")
    arrow(a,.09,.79,.18,.79)
    a.text(.065,.68,"A",ha="center",color=B,weight="bold")
    a.text(.21,.68,"B",ha="center",color=O,weight="bold")
    a.scatter(.135,.51,s=90,marker="D",facecolors="white",edgecolors=T,linestyle="--",linewidths=1)
    a.text(.135,.39,"C missing",ha="center",color=T,fontsize=7.7)
    a.text(.025,.18,r"$f=(2r_A+r_C)/3$",fontsize=10)
    arrow(a,.245,.59,.315,.59)
    a.text(.28,.68,"complete",ha="center",fontsize=7,color=C)
    xs=[.36,.50,.64,.78,.92]
    # Ordered chain is the adjacent placement path including the two ties.
    for j,xx in enumerate(xs):
        if j in (1,3):
            a.add_patch(Rectangle((xx-.055,.28),.11,.58,facecolor="#F2EEE4",edgecolor="none",zorder=0))
        if j<4:arrow(a,xx+.055,.91,xs[j+1]-.055,.91)
        for k,g in enumerate("ABC"):
            yy=.37+.19*(float(ranks[j][k])-1)
            node(a,xx+(-.019,0,.019)[k],yy,g,65)
        a.text(xx,.23,["C<A<B","C=A<B","A<C<B","A<B=C","A<B<C"][j],ha="center",fontsize=6.9)
        a.text(xx,.10,str(scores[j]),ha="center",weight="bold",color=T,fontsize=9)
    a.text(.32,.91,"",color=C)
    a.text(.305,.10,"Score",ha="right",fontsize=7,color=C)
    a.text(.305,.51,"Rank",ha="right",fontsize=7,color=C,rotation=90)
    for y in (.37,.56,.75):
        a.plot([.325,.965],[y,y],lw=.45,color=G,zorder=0)
    a.text(.50,.82,"tie",ha="center",fontsize=7,color=C)
    a.text(.78,.82,"tie",ha="center",fontsize=7,color=C)
    # Distinct role colors and marker shapes keep the figure interpretable in grayscale.
    a.text(.025,.035,"A / B observed",fontsize=7,color=C)
    a.text(.32,.035,"All five weak orders; only three distinct scores",fontsize=7.5,color=C)
    fig.add_artist(Line2D([.055,.945],[.525,.525],transform=fig.transFigure,color=G,lw=.7))
    # Bottom panels, all based on the same example; no ornamental graphics.
    b=panel(fig,[.055,.115,.37,.34],"b","Shared threshold")
    def bx(v):return .13+.79*(float(v)-1)/(.70)
    b.text(.01,.91,r"$[a,b]=[0,1/3]$",fontsize=8.6)
    b.text(.01,.80,r"$T_r=\bigcup_{s\in S_r}[s-b,s-a]$",fontsize=9)
    b.add_patch(Rectangle((bx(F(4,3)),.16),bx(F(5,3))-bx(F(4,3)),.52,facecolor="#E6F0EF",edgecolor="none"))
    for j,v in enumerate(s):seg(b,bx(v-env[1]),bx(v),.64-j*.065,C,1.1)
    b.text(.01,.575,r"$T_1$",va="center")
    seg(b,bx(F(4,3)),bx(F(5,3)),.36,C)
    b.text(.01,.36,r"$T_2$",va="center")
    seg(b,bx(F(4,3)),bx(F(5,3)),.21,T,3.0)
    b.text(.01,.21,r"$T$",va="center",color=T,weight="bold")
    for v in (F(1),F(4,3),F(5,3)):
        b.text(bx(v),.10,str(v),ha="center",fontsize=7.5,color=C)
    b.text(.53,.01,"Candidate cutoff",ha="center",fontsize=7.5)
    c=panel(fig,[.47,.115,.25,.34],"c","Decisions")
    def cx(v):return .31+.64*(float(v)-4/3)/(4/3)
    c.text(.02,.91,r"$f>t$",fontsize=9)
    c.add_patch(Rectangle((cx(F(4,3)),.20),cx(F(5,3))-cx(F(4,3)),.52,facecolor="#E6F0EF",edgecolor="none"))
    for y,(l,u),name,col in zip((.65,.45,.25),z["specimen_bounds"],("Neg.","Abstain","Pos."),(T,C,T)):
        c.text(.0,y,name,va="center",fontsize=7.4,color=col)
        seg(c,cx(l),cx(u),y,col,1.6)
    for v in (F(4,3),F(5,3),F(8,3)):
        c.text(cx(v),.10,str(v),ha="center",fontsize=7.2,color=C)
    c.text(.60,.01,"Score",ha="center",fontsize=7.5)
    c.text(.40,.78,"Cutoff",ha="center",fontsize=7,color=C)
    d=panel(fig,[.76,.115,.19,.34],"d","BA certificate")
    d.text(.0,.91,"Labels: 0, 1, 1",fontsize=7.5,color=C)
    # BA can attain only two values here, not a filled continuum.
    d.plot([.22,.83],[.62,.62],color=G,lw=.9)
    d.plot([.22,.83],[.32,.32],color=G,lw=.9)
    d.text(.0,.62,"1",va="center",fontsize=8)
    d.text(.0,.32,"3/4",va="center",fontsize=8)
    d.plot([.30,.77],[.62,.62],color=T,lw=1.8)
    d.scatter(.30,.62,s=15,color=T,zorder=3)
    d.scatter(.77,.62,s=18,facecolors="white",edgecolors=T,zorder=3)
    d.plot([.30,.77],[.32,.32],color=T,lw=1.8)
    d.scatter([.30,.77],[.32,.32],s=15,color=T,zorder=3)
    d.text(.30,.19,"4/3",ha="center",fontsize=7.2,color=C)
    d.text(.77,.19,"5/3",ha="center",fontsize=7.2,color=C)
    d.text(.55,.10,"Cutoff",ha="center",fontsize=7.5)
    d.text(.52,.00,r"$[3/4,1]$",ha="center",fontsize=9,color=T,weight="bold")
    fig.text(.055,.035,"Synthetic example. Evaluation labels enter BA only. Outer-only bounds are conditional on feasibility.",fontsize=7.2,color=C)
    return fig

def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);args=p.parse_args()
    font=font_manager.findfont(font_manager.FontProperties(family="Liberation Sans"),fallback_to_default=False)
    args.out.mkdir(parents=True,exist_ok=False)
    with plt.rc_context({"font.family":"Liberation Sans","font.size":8,"text.color":I,
                         "pdf.fonttype":42,"svg.fonttype":"none","figure.facecolor":"white","savefig.facecolor":"white"}):
        fig=figure();fig.canvas.draw()
        for ext in ("png","svg","pdf"):fig.savefig(args.out/f"methodological_framework.{ext}",dpi=600)
        plt.close(fig)
    files=[Path(__file__).resolve(),ROOT/"src/rankcert/rational.py",ROOT/"tools/plot_publication_candidate.py",ROOT/"docs/FIGURE1_VECTOR_V10.md"]
    m={"status":"author_review_candidate","width_mm":W,"height_mm":H,"dpi":600,"font":"Liberation Sans",
       "font_sha256":sha(Path(font)),"matplotlib":matplotlib.__version__,"source_sha256":{str(f.relative_to(ROOT)):sha(f) for f in files},
       "outputs":{f.name:sha(f) for f in sorted(args.out.iterdir())}}
    (args.out/"manifest.json").write_text(json.dumps(m,indent=2)+"\n")
if __name__=="__main__":main()
