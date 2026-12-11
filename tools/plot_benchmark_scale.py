"""Render matched certification and scalability candidates from archived evidence."""
import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from plot_verified_replay import checked_data, DEFAULT_INPUT, ROOT, STYLE, digest

SCALE = {
    "research/contribution_audit/results/scalability_2026-12-10.json": "2d854b4e0c0380ac0a8432a0ad3381cd55f887be",
    "research/contribution_audit/results/rss_audit_2026-12-10.json": "f6badb94cc6c70d59bf5aa44f2ce7b3d002dbafe",
}
# The expected Git blobs are immutable evidence identifiers, not checksums of a new experiment.
BLUE, ORANGE = "#0072B2", "#D55E00"
WIDTH = 175 / 25.4
METHODS = {
    "hull": ("Hull (float)", BLUE, "o", "-"),
    "chain": ("Chain (float)", "#009E73", "v", "--"),
    "dp": ("DP (float)", "#777777", "x", ":"),
    "box": ("Box (float)", ORANGE, "s", "--"),
    "rational": ("Fraction", "#CC79A7", "D", "-"),
    "integer": ("Scaled integer", "#332288", "^", "-."),
}


def load_scale():
    out = []
    for name, expected in SCALE.items():
        raw = (ROOT / name).read_bytes()
        blob = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
        if blob != expected:
            raise ValueError(f"Unexpected source blob: {name}: {blob}")
        out.append(json.loads(raw))
    return out


def summarize(data):
    fixed, shared = [], []
    src = data["source/solvers.json"]["summary"]
    for k in sorted({r["k"] for r in src}):
        group = {r["method"]: r for r in src if r["k"] == k}
        assert group["hull"]["n"] == group["box"]["n"] == 720
        for method, key in [("Exact", "hull"), ("Box", "box")]:
            row = group[key]
            fixed.append(dict(dataset="Osimertinib", missing=k, method=method,
                              cases=row["n"], accepted=row["accepted"], wrong=row["wrong"],
                              coverage=row["accepted"]/row["n"], mean_score_width=row["mean_width"]))
    src = data["source/shared.json"]
    rows = src["rows"]
    sizes = {r["line"]: len(r["eval_samples"]) for r in src["folds"]}
    assert len(rows) == 604 and len(sizes) == 4 and all(n == 7 for n in sizes.values())
    assert all(r["cutoff_status"] == "exact" and r["feasible"] for r in rows)
    for k in sorted({r["k"] for r in rows}):
        subset = [r for r in rows if r["k"] == k]
        for method, key in [("Shared", "exact"), ("Independent", "outer")]:
            lo = statistics.mean(r[key][0] for r in subset)
            hi = statistics.mean(r[key][1] for r in subset)
            shared.append(dict(dataset="Osimertinib", missing=k, method=method,
                               cohorts=len(subset), evaluation_cases=sum(sizes[r["line"]] for r in subset),
                               mean_lower=lo, mean_upper=hi, mean_width=hi-lo,
                               invariant_accepted=sum(r["accepted"] for r in subset) if method=="Shared" else "",
                               invariant_wrong=sum(r["wrong"] for r in subset) if method=="Shared" else ""))
    khan = data["khan/khan.json"]
    assert khan["source_train"] == 63 and khan["source_test"] == 20
    for r in sorted(khan["aggregate"], key=lambda r:r["k"]):
        k = r["k"]
        assert r["n"] == 2400 and r["cohorts"] == r["feasible"] == r["gap_pass"] == 120
        for method, key in [("Exact", "exact"), ("Box", "box")]:
            fixed.append(dict(dataset="Khan", missing=k, method=method, cases=r["n"],
                              accepted=r[key+"_accepted"], wrong=r[key+"_wrong"],
                              coverage=r[key+"_accepted"]/r["n"], mean_score_width=r[key+"_width"]))
        for method, key in [("Shared", "shared"), ("Independent", "ind")]:
            lo, hi = r[key+"_lo"], r[key+"_hi"]
            shared.append(dict(dataset="Khan", missing=k, method=method, cohorts=r["cohorts"],
                               evaluation_cases=r["shared_eval_n"], mean_lower=lo, mean_upper=hi,
                               mean_width=hi-lo,
                               invariant_accepted=r["shared_accepted"] if method=="Shared" else "",
                               invariant_wrong=r["shared_wrong"] if method=="Shared" else ""))
    for row in fixed:
        assert 0 <= row["wrong"] <= row["accepted"] <= row["cases"]
    for row in shared:
        assert 0 <= row["mean_lower"] <= row["mean_upper"] <= 1
    for rows, names, metric, sign in [(fixed, ("Exact","Box"), "coverage", 1),
                                       (shared, ("Shared","Independent"), "mean_width", -1)]:
        idx = {(r["dataset"],r["missing"],r["method"]):r[metric] for r in rows}
        for d,k,m in idx:
            if m == names[0]:
                assert sign*(idx[d,k,names[0]]-idx[d,k,names[1]]) >= -1e-12
    return fixed, shared


def benchmark(fixed, shared):
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 4.8), layout="constrained")
    for i, d in enumerate(("Osimertinib", "Khan")):
        for j, (rows, names, key, label) in enumerate([
            (fixed, ("Exact", "Box"), "coverage", "Certified cases (%)"),
            (shared, ("Shared", "Independent"), "mean_width", "Mean BA bound width (pp)")
        ]):
            ax = axes[i,j]
            for method, color, marker, ls in zip(names, (BLUE,ORANGE), ("o","s"), ("-","--")):
                sub = sorted((r for r in rows if r["dataset"]==d and r["method"]==method),
                             key=lambda r:r["missing"])
                x = [r["missing"] for r in sub]
                ax.plot(x,[r[key] for r in sub],color=color,marker=marker,ls=ls,label=method)
            ax.set(title=f"({chr(97+2*i+j)}) {d}: " + ("fixed cutoff" if j==0 else "reference-assisted"),
                   xlabel="Missing genes (of 100)", ylabel=label, xticks=x, ylim=(-.025,1.025))
            ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0,symbol=""))
            ax.legend(loc="best")
    return fig


def scale_figure(timing, rss):
    t, m = timing["result"], rss["result"]
    assert t["status"] == "synthetic_scalability_complete" and t["cases"] == 1110
    assert m["status"] == "rss_reset_audit_complete" and m["cases"] == 222
    assert m["control"]["status"] == "rss_control_passed"
    fig, axes = plt.subplots(1,2,figsize=(WIDTH,3.2),layout="constrained")
    for method, (label, color, marker, ls) in METHODS.items():
        for ax, result, key, unit in [(axes[0],t,"median_ms",1),
                                     (axes[1],m,"max_peak_above_reset",2**20)]:
            rows = sorted((r for r in result["aggregate"] if r["method"]==method),key=lambda r:r["p"])
            assert rows and all(r[key]>0 for r in rows)
            ax.plot([r["p"] for r in rows],[r[key]/unit for r in rows],
                    label=label,color=color,marker=marker,ls=ls)
    for ax, title, ylabel in zip(axes, ("(a) Runtime", "(b) Incremental resident memory"),
                                ("Median runtime (ms)","Maximum post-reset RSS increase (MiB)")):
        ax.set(xscale="log",yscale="log",xlabel="Panel size (genes)",ylabel=ylabel,title=title)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="outside upper center",ncol=3)
    return fig


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    meta, data=checked_data(DEFAULT_INPUT)
    timing,rss=load_scale()
    fixed,shared=summarize(data)
    out=args.out
    out.mkdir(parents=True,exist_ok=False)
    with plt.style.context(STYLE):
        for stem, fig in [("matched_benchmark",benchmark(fixed,shared)),("scalability_memory",scale_figure(timing,rss))]:
            for ext in ("pdf","svg","png"):
                fig.savefig(out/f"{stem}.{ext}",dpi=600)
            plt.close(fig)
    write_csv(out/"fixed_cutoff.csv",fixed)
    write_csv(out/"shared_cutoff.csv",shared)
    # Include only verified inputs consumed by checked_data, not arbitrary manifest entries.
    names=["source/solvers.json","source/shared.json","target/external_alias.json","khan/khan.json"]+[
        f"{mode}/verification.json" for mode in ("core","source","target","khan")]
    sources={str((DEFAULT_INPUT/k).relative_to(ROOT)):meta["sha256"][k] for k in names}
    sources[str((DEFAULT_INPUT/"provenance.json").relative_to(ROOT))]=digest(DEFAULT_INPUT/"provenance.json")
    for name in SCALE:
        sources[name]=digest(ROOT/name)
    for name in ("tools/plot_verified_replay.py","tools/publication.mplstyle","tools/plot_benchmark_scale.py"):
        sources[name]=digest(ROOT/name)
    manifest={"status":"publication_candidates_not_manuscript_freeze","matplotlib":matplotlib.__version__,
              "replay_tested_commit":meta["tested_commit"],"source_sha256":sources,
              "outputs":{p.name:digest(p) for p in sorted(out.iterdir())}}
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
