"""Render diagnostic figures directly from the verified standalone replay.

These are not final manuscript artwork. No scores are refitted and no archived
outputs are modified. All consumed JSON files must match the replay manifest.
"""
import argparse
import hashlib
import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "results/replay/fresh-2026-12-09"
STYLE = ROOT / "tools/publication.mplstyle"
WIDTH = 175 / 25.4
BLUE, ORANGE, GREEN, NEUTRAL = "#0072B2", "#D55E00", "#009E73", "#555555"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked_data(snapshot):
    meta = json.loads((snapshot / "provenance.json").read_text(encoding="utf-8"))
    names = ("source/solvers.json", "source/shared.json",
             "target/external_alias.json", "khan/khan.json")
    data = []
    for name in names:
        path = snapshot / name
        if digest(path) != meta["sha256"][name]:
            raise ValueError(f"Replay artifact checksum mismatch: {name}")
        data.append(json.loads(path.read_text(encoding="utf-8")))
    for mode in ("core", "source", "target", "khan"):
        name = f"{mode}/verification.json"
        path = snapshot / name
        if digest(path) != meta["sha256"][name]:
            raise ValueError(f"Verification checksum mismatch: {name}")
        report = json.loads(path.read_text(encoding="utf-8"))
        if (report["status"], report["commit"], report["mode"]) != (
            "passed", meta["tested_commit"], mode
        ):
            raise ValueError(f"Replay not passed: {mode}")
    return meta, dict(zip(names, data))


def panel(ax, label):
    ax.text(0, 1.025, label, transform=ax.transAxes, fontweight="bold",
            va="bottom", ha="left")


def pairplot(ax, x, first, second, ylabel, names, unit_interval=False):
    ax.plot(x, first, color=BLUE, marker="o", label=names[0])
    ax.plot(x, second, color=ORANGE, marker="s", linestyle="--", label=names[1])
    ax.set(xlabel="Missing genes", ylabel=ylabel, xticks=x)
    if unit_interval:
        ax.set_ylim(-0.03, 1.03)
    ax.legend(loc="best")


def solver_figure(data):
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.65), layout="constrained")
    rows = {(r["k"], r["method"]): r for r in data["summary"]}
    k = sorted({r["k"] for r in data["summary"]})
    a = [rows[(i, "hull")] for i in k]
    b = [rows[(i, "box")] for i in k]
    pairplot(axes[0], k, [r["accepted"] / r["n"] for r in a],
             [r["accepted"] / r["n"] for r in b], "Certified fraction",
             ("Exact (hull)", "Box"), True)
    pairplot(axes[1], k, [r["mean_width"] for r in a],
             [r["mean_width"] for r in b], "Mean score-interval width",
             ("Exact (hull)", "Box"))
    for ax, label in zip(axes, ("(a)", "(b)")):
        panel(ax, label)
    return fig


def shared_figure(data):
    rows = data["rows"]
    if any(r["cutoff_status"] != "exact" or not r["feasible"] for r in rows):
        raise ValueError("Shared plot requires exact, feasible cutoff cases")
    k = sorted({r["k"] for r in rows})
    def series(key, i):
        return [statistics.mean(r[key][i] for r in rows if r["k"] == m) for m in k]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.65), layout="constrained")
    for i, label in enumerate(("Mean lower BA bound", "Mean upper BA bound")):
        pairplot(axes[i], k, series("exact", i), series("outer", i),
                 label, ("Shared cutoff", "Independent cutoffs"), True)
        panel(axes[i], ("(a)", "(b)")[i])
    return fig


def target_figure(data):
    raw, corrected = data["raw"]["rows"], data["corrected"]["rows"]
    if [r["gsm"] for r in raw] != [r["gsm"] for r in corrected]:
        raise ValueError("Target row order differs")
    y = list(range(len(raw)))
    mid = [(r["lower"] + r["upper"]) / 2 for r in raw]
    half = [(r["upper"] - r["lower"]) / 2 for r in raw]
    if any(abs(r["lower"] - r["upper"]) > 1e-10 for r in corrected):
        raise ValueError("Reconciled scores are not point intervals")
    fig, ax = plt.subplots(figsize=(WIDTH, 3.45), layout="constrained")
    ax.errorbar(mid, y, xerr=half, fmt="none", ecolor=BLUE, capsize=2.5,
                label="Raw-panel exact interval")
    ax.scatter([r["lower"] for r in corrected], y, marker="D", s=18,
               color=ORANGE, label="Reconciled score", zorder=3)
    ax.axvline(0, color=NEUTRAL, linestyle=":", label="Fixed cutoff")
    ax.set(yticks=y, yticklabels=[f'{r["state"]} | {r["gsm"]}' for r in raw],
           xlabel="Affine classifier score")
    ax.invert_yaxis()
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=7)
    return fig


def khan_figure(data):
    a = sorted(data["aggregate"], key=lambda r: r["k"])
    k = [r["k"] for r in a]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.65), layout="constrained")
    pairplot(axes[0], k, [r["exact_coverage"] for r in a],
             [r["box_coverage"] for r in a], "Certified fraction",
             ("Exact", "Box"), True)
    pairplot(axes[1], k, [r["shared_lo"] for r in a],
             [r["ind_lo"] for r in a], "Mean lower BA bound",
             ("Shared cutoff", "Independent cutoffs"), True)
    for ax, label in zip(axes, ("(a)", "(b)")):
        panel(ax, label)
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot", type=Path, default=DEFAULT_INPUT)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    meta, data = checked_data(a.snapshot)
    # Strictly parse style before rendering. Do not silently fall back.
    matplotlib.rc_params_from_file(STYLE, fail_on_error=True, use_default_template=False)
    a.out.mkdir(parents=True, exist_ok=False)
    tasks = [
        ("rank_completion", solver_figure, "source/solvers.json"),
        ("shared_threshold", shared_figure, "source/shared.json"),
        ("target_alias", target_figure, "target/external_alias.json"),
        ("khan_benchmark", khan_figure, "khan/khan.json"),
    ]
    report = {"status": "diagnostic_replay_figures_not_final_manuscript",
              "tested_commit": meta["tested_commit"],
              "matplotlib": matplotlib.__version__,
              "style_sha256": digest(STYLE), "figures": {}}
    with plt.style.context(STYLE):
        for stem, build, name in tasks:
            fig = build(data[name])
            outputs = {}
            for ext in ("pdf", "svg", "png"):
                path = a.out / f"{stem}.{ext}"
                fig.savefig(path, dpi=600)
                outputs[path.name] = digest(path)
            plt.close(fig)
            report["figures"][stem] = {"input": name,
                "input_sha256": meta["sha256"][name], "outputs": outputs}
    (a.out / "manifest.json").write_text(json.dumps(report, indent=2) + "\n",
                                         encoding="utf-8")


if __name__ == "__main__":
    main()
