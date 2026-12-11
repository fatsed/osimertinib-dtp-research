"""Journal-neutral layout pilot using the exact archived benchmark summaries."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
from plot_verified_replay import ROOT, DEFAULT_INPUT, checked_data
from plot_benchmark_scale import summarize

STYLE = ROOT / "tools/publication_v2.mplstyle"
PALETTE = ("#245579", "#B76436")
OLD = ROOT / "results/publication_candidates/2026-12-11-benchmarks"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def draw(fixed, shared):
    fig, axes = plt.subplots(2, 2, figsize=(175/25.4, 110/25.4))
    fig.subplots_adjust(left=.115, right=.97, bottom=.135, top=.805,
                        wspace=.32, hspace=.50)
    specs = ((fixed, ("Exact","Box"), "coverage", "Certified cases (%)"),
             (shared, ("Shared","Independent"), "mean_width", "Mean BA width (pp)"))
    for j, (rows, names, metric, ylabel) in enumerate(specs):
        for i, dataset in enumerate(("Osimertinib", "Khan")):
            ax = axes[i,j]
            for method, color, marker, ls in zip(names, PALETTE, ("o","s"), ("-","--")):
                sub = sorted((r for r in rows if r["dataset"]==dataset and r["method"]==method),
                             key=lambda r:r["missing"])
                x = [r["missing"] for r in sub]
                ax.plot(x, [100*r[metric] for r in sub], color=color, marker=marker,
                        ls=ls, markerfacecolor="white", markeredgewidth=1, clip_on=False)
            ax.set(xlim=(-1,31), ylim=(0,100), xticks=(0,10,20,30), ylabel=ylabel)
            ax.yaxis.set_major_locator(MultipleLocator(25))
            ax.grid(axis="y")
            ax.set_title(dataset, loc="left", pad=5)
            ax.text(-.16,1.12,chr(97+2*i+j),transform=ax.transAxes,
                    fontsize=10,fontweight="bold",ha="left",va="center")
            if i == 1:
                ax.set_xlabel("Missing genes (of 100)")
        left, bottom, width, height = axes[0,j].get_position().bounds
        center = left+width/2
        fig.text(center,.955,("Fixed cutoff","Reference-assisted")[j],
                 ha="center",va="center",fontsize=10,fontweight="medium")
        handles = [Line2D([],[],color=c,marker=m,ls=ls,markerfacecolor="white",
                          markeredgewidth=1,label=n)
                   for n,c,m,ls in zip(names,PALETTE,("o","s"),("-","--"))]
        fig.legend(handles=handles,loc="center",bbox_to_anchor=(center,.9),
                   ncol=2,handlelength=2.1,columnspacing=1.5)
    return fig


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    # No silent font substitution.
    font=font_manager.findfont(font_manager.FontProperties(family="Liberation Sans"),
                               fallback_to_default=False)
    assert font_manager.FontProperties(fname=font).get_name()=="Liberation Sans"
    meta,data=checked_data(DEFAULT_INPUT)
    fixed,shared=summarize(data)
    assert len(fixed)==len(shared)==16
    old_manifest=json.loads((OLD/"manifest.json").read_text())
    for name in ("fixed_cutoff.csv","shared_cutoff.csv"):
        assert sha(OLD/name)==old_manifest["outputs"][name]
    out=args.out
    out.mkdir(parents=True,exist_ok=False)
    with plt.style.context(STYLE):
        fig=draw(fixed,shared)
        for ext in ("pdf","svg","png"):
            fig.savefig(out/f"matched_benchmark_v2.{ext}",dpi=600)
        plt.close(fig)
    names=["source/solvers.json","source/shared.json","target/external_alias.json","khan/khan.json"]+[
        f"{m}/verification.json" for m in ("core","source","target","khan")]
    inputs={str((DEFAULT_INPUT/k).relative_to(ROOT)):meta["sha256"][k] for k in names}
    for p in (DEFAULT_INPUT/"provenance.json",OLD/"manifest.json",OLD/"fixed_cutoff.csv",
              OLD/"shared_cutoff.csv",STYLE,ROOT/"tools/plot_benchmark_scale.py",
              ROOT/"tools/plot_verified_replay.py",Path(__file__).resolve()):
        inputs[str(p.relative_to(ROOT))]=sha(p)
    manifest={"status":"visual_pilot_not_author_approved","matplotlib":matplotlib.__version__,
              "font_family":"Liberation Sans","font_sha256":sha(Path(font)),
              "font_package":subprocess.check_output(["dpkg-query","-W","fonts-liberation"],text=True).strip(),
              "width_mm":175,"height_mm":110,"dpi":600,
              "source_sha256":inputs,"outputs":{p.name:sha(p) for p in sorted(out.iterdir())}}
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")


if __name__=="__main__":
    main()
