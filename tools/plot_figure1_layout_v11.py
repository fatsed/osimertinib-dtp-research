"""V11 Figure 1: vector diagram of a verified rank-completion example."""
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
W,H=175,112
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
    # Equal panel columns and rows. Every label is rendered at physical point size.
    a=fig.add_axes([.105,.60,.355,.28])
    b=fig.add_axes([.615,.60,.335,.28])
    c=fig.add_axes([.105,.135,.355,.28])
    d=fig.add_axes([.615,.135,.335,.28])
    for ax,label in zip((a,b,c,d),("a   Rank completion","b   Reference cutoff sets","c   Invariant decisions","d   Attainable BA")):
        ax.set_title(label,loc="left",fontsize=9.3,fontweight="bold",pad=8)
        ax.spines["top"].set_visible(False);ax.spines["right"].set_visible(False)
        for sp in ax.spines.values():sp.set_color("#899199");sp.set_linewidth(.55)
        ax.tick_params(axis="both",labelsize=7.5,length=2.5,width=.55,pad=3)
        ax.set_axisbelow(True)
    # Top-left: actual rank axis; avoid horizontal offsets by drawing large hollow
    # observed markers around a smaller filled C marker at ties.
    a.set(xlim=(-.45,4.45),ylim=(.7,3.3),yticks=[1,2,3],ylabel="Average rank",
          xticks=range(5),xticklabels=["< A","= A","A–B","= B","> B"])
    a.set_xlabel("Position of missing C")
    a.grid(axis="y",color=G,lw=.55)
    for j in (1,3):a.axvspan(j-.36,j+.36,facecolor="#F2EEE4",zorder=0)
    for k,(col,m,ls,name) in enumerate(((B,"o",":","A"),(O,"s","--","B"),(T,"D","-","C"))):
        ys=[float(rr[k]) for rr in ranks]
        a.plot(range(5),ys,ls=ls,color=col,lw=1.0,marker=m,ms=6.2 if k<2 else 3.4,
               mfc="white" if k<2 else col,mec=col,mew=1.0,zorder=3+k,label=name)
    # Shared legend in a reserved strip above the plotting panels.
    fig.legend(handles=[Line2D([],[],marker=m,color=col,ls=ls,mfc="white" if i<2 else col,label=lab,ms=4.5)
                  for i,(m,col,ls,lab) in enumerate((("o",B,":","A observed"),("s",O,"--","B observed"),("D",T,"-","C missing")))],
               loc="center left",bbox_to_anchor=(.10,.965),ncol=3,fontsize=7.4,
               frameon=False,handlelength=1.5,columnspacing=1.1,borderaxespad=0)
    fig.text(.95,.965,r"$f=(2r_A+r_C)/3$",fontsize=9.0,ha="right",va="center")
    # Exact union contributors and shared intersection.
    b.set(xlim=(.96,1.72),ylim=(-.5,4.65),yticks=[0,1.4,3.1],
          yticklabels=[r"$T$",r"$T_2$",r"$T_1$"],xticks=[1,4/3,5/3],
          xticklabels=["1","4/3","5/3"],xlabel="Candidate cutoff")
    b.axvspan(4/3,5/3,color="#E6F0EF",zorder=0)
    for j,v in enumerate(s):
        seg(b,float(v-env[1]),float(v),2.5+j*.6,C,1.2)
    seg(b,4/3,5/3,1.4,C)
    seg(b,4/3,5/3,0,T,2.5)
    b.spines["left"].set_visible(False);b.tick_params(axis="y",length=0)
    # Bottom-left: exact score extrema; a common cutoff region.
    c.set(xlim=(1.19,2.83),ylim=(-.5,2.5),yticks=[0,1,2],
          yticklabels=["Positive","Abstain","Negative"],xticks=[4/3,5/3,8/3],
          xticklabels=["4/3","5/3","8/3"],xlabel="Affine score")
    c.axvspan(4/3,5/3,color="#E6F0EF",zorder=0)
    for y,(l,u),col in zip((2,1,0),z["specimen_bounds"],(T,C,T)):
        seg(c,float(l),float(u),y,col)
    c.spines["left"].set_visible(False);c.tick_params(axis="y",length=0)
    # Bottom-right: the two attainable BA values, not a continuous filled band.
    d.set(xlim=(1.30,1.70),ylim=(.69,1.06),yticks=[.75,1],yticklabels=["0.75","1.00"],
          xticks=[4/3,5/3],xticklabels=["4/3","5/3"],xlabel="Shared cutoff",ylabel="BA")
    d.axvspan(4/3,5/3,color="#E6F0EF",zorder=0)
    d.plot([4/3,5/3],[.75,.75],color=T,lw=1.7)
    d.plot([4/3,5/3],[1,1],color=T,lw=1.7)
    d.plot([4/3,5/3],[.75,.75],"o",color=T,ms=3.5)
    d.plot(4/3,1,"o",color=T,ms=3.5)
    d.plot(5/3,1,"o",mfc="white",mec=T,ms=4.3,mew=.9)
    d.text(1.5,.875,r"$[3/4,1]$",ha="center",color=T,fontsize=10)
    return fig

def check_text(fig):
    # Reject text-text collisions and off-canvas text before exporting.
    from itertools import combinations
    fig.canvas.draw(); renderer=fig.canvas.get_renderer()
    items=list(fig.texts)
    for ax in fig.axes:
        items.extend(ax.texts)
        items.extend([ax.xaxis.label,ax.yaxis.label,ax.title,ax._left_title,ax._right_title])
        items.extend(ax.get_xticklabels()+ax.get_yticklabels())
    for legend in fig.legends:items.extend(legend.get_texts())
    boxes=[]
    for t in items:
        if not t.get_visible() or not t.get_text().strip():continue
        box=t.get_window_extent(renderer)
        assert box.x0>=0 and box.y0>=0 and box.x1<=fig.bbox.width and box.y1<=fig.bbox.height, t.get_text()
        boxes.append((t.get_text(),box))
    for (a,x),(b,y) in combinations(boxes,2):
        overlap_x=min(x.x1,y.x1)-max(x.x0,y.x0)
        overlap_y=min(x.y1,y.y1)-max(x.y0,y.y0)
        assert overlap_x<=0 or overlap_y<=0,(a,b,overlap_x,overlap_y)
    return len(boxes)

def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);args=p.parse_args()
    font=font_manager.findfont(font_manager.FontProperties(family="Liberation Sans"),fallback_to_default=False)
    args.out.mkdir(parents=True,exist_ok=False)
    with plt.rc_context({"font.family":"Liberation Sans","font.size":8,"text.color":I,
                         "pdf.fonttype":42,"svg.fonttype":"none","figure.facecolor":"white","savefig.facecolor":"white"}):
        fig=figure();n_text=check_text(fig)
        for ext in ("png","svg","pdf"):fig.savefig(args.out/f"methodological_framework.{ext}",dpi=600)
        plt.close(fig)
    files=[Path(__file__).resolve(),ROOT/"src/rankcert/rational.py",ROOT/"tools/plot_publication_candidate.py",ROOT/"docs/FIGURE1_LAYOUT_V11.md"]
    m={"status":"author_review_candidate","width_mm":W,"height_mm":H,"dpi":600,"nonoverlapping_text_labels":n_text,"font":"Liberation Sans",
       "font_sha256":sha(Path(font)),"matplotlib":matplotlib.__version__,"source_sha256":{str(f.relative_to(ROOT)):sha(f) for f in files},
       "outputs":{f.name:sha(f) for f in sorted(args.out.iterdir())}}
    (args.out/"manifest.json").write_text(json.dumps(m,indent=2)+"\n")
if __name__=="__main__":main()
