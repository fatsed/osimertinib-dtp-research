"""Build two journal-neutral candidate figures; no new benchmark or refitting."""
import argparse
import hashlib
import json
from fractions import Fraction as F
from itertools import product
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
BASE = 'research/independent_benchmarks/results/'
INPUTS = {
    BASE + 'mile_evaluation_only_audit_2026-12-10.json': 'e64ef5177deec328fd73d113ba553a24ebd81488',
    BASE + 'mile_reference_sensitivity_2026-12-10.json': 'dc7382506f74a5a42519cc67091b2ebdeecdd337',
}
BLUE, ORANGE, GRAY = '#0072B2', '#D55E00', '#666666'
STYLE = {'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.labelsize': 9,
         'axes.titlesize': 10, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
         'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .8,
         'legend.frameon': False, 'legend.fontsize': 8, 'pdf.fonttype': 42,
         'svg.fonttype': 'none', 'figure.facecolor': 'white', 'savefig.facecolor': 'white'}


def checked_inputs(root):
    data, manifest = [], {}
    for path, expected in INPUTS.items():
        raw = (root / path).read_bytes()
        blob = hashlib.sha1(f'blob {len(raw)}\0'.encode() + raw).hexdigest()
        if blob != expected:
            raise ValueError(f'Unexpected input blob: {path}: {blob}')
        data.append(json.loads(raw))
        manifest[path] = {'git_blob': blob, 'sha256': hashlib.sha256(raw).hexdigest()}
    return data, manifest


def attainable(w, x):
    p = len(w)
    known = [i for i, v in enumerate(x) if v is not None]
    sign = lambda a, b: (a > b) - (a < b)
    out = set()
    for r in product(range(p), repeat=p):
        if set(r) != set(range(max(r) + 1)):
            continue
        if any(sign(x[i], x[j]) != sign(r[i], r[j]) for i in known for j in known):
            continue
        ranks = [1 + sum(t < v for t in r) + F(r.count(v) - 1, 2) for v in r]
        out.add(sum(wi * ri for wi, ri in zip(w, ranks)) / p)
    return sorted(out)


def segments(ax, intervals, y, color):
    for l, u in intervals:
        ax.plot([float(l), float(u)], [y, y], color=color, lw=2.3,
                marker='o', ms=3.8, solid_capstyle='butt')


def geometry():
    s = attainable([1, 0], [0, None])
    assert s == [F(1, 2), F(3, 4), F(1)]
    fig, axes = plt.subplots(2, 1, figsize=(175/25.4, 110/25.4), layout='constrained')
    ax = axes[0]
    ax.set_title('(a) Tie-aware connectivity: one reference', loc='left', fontweight='bold')
    segments(ax, [(t, t) for t in s], 3, BLUE)
    for v, label in zip(s, ['1/2', '3/4 (tie)', '1']):
        ax.annotate(label, (float(v), 3), xytext=(0, 7), textcoords='offset points', ha='center', fontsize=8)
    for width, y in [(F(1, 4), 2), (F(1, 10), 1)]:
        segments(ax, [(v - width, v) for v in s], y, BLUE if y == 2 else ORANGE)
    ax.plot([float(s[0] - F(1, 10)), float(s[-1])], [0, 0], '--', color=GRAY, lw=1.5)
    ax.set(yticks=[0, 1, 2, 3], yticklabels=['Outer hull (b−a=1/10)', 'Feasible (b−a=1/10)',
           'Feasible (b−a=1/4)', 'Attainable scores'], xlabel='Score / candidate cutoff',
           xlim=(.19, 1.06), ylim=(-.45, 3.65), xticks=[.25, .4, .5, .65, .75, .9, 1.0])
    ax.spines['left'].set_visible(False)
    ax.tick_params(axis='y', length=0)
    ax = axes[1]
    ax.set_title('(b) Shared cutoff: a nonempty outer hull can hide infeasibility', loc='left', fontweight='bold')
    w = [-2, -2, -1]
    s1, s2 = attainable(w, [0, 0, None]), attainable(w, [0, 1, 0])
    assert not set(s1) & set(s2) and min(s1) < s2[0] < max(s1)
    segments(ax, [(t, t) for t in s1], 3, BLUE)
    ax.plot([float(min(s1)), float(max(s1))], [2, 2], '--', color=GRAY, lw=1.5)
    segments(ax, [(t, t) for t in s2], 1, ORANGE)
    ax.axvline(float(s2[0]), ls=':', color=GRAY, lw=1)
    ax.text(float(s2[0]), .17, 'Outer intersection only; true intersection empty', fontsize=8, ha='center', va='bottom', bbox={'facecolor': 'white', 'edgecolor': 'none', 'pad': 1})
    ax.set(yticks=[1, 2, 3], yticklabels=['Reference 2: feasible', 'Reference 1: outer hull', 'Reference 1: feasible'],
           xlabel='Candidate cutoff (point envelope)', ylim=(-.05, 3.5),
           xticks=[-11/3, -3.5, -10/3, -3], xticklabels=['−11/3', '−7/2', '−10/3', '−3'], xlim=(-3.76, -2.94))
    ax.spines['left'].set_visible(False)
    ax.tick_params(axis='y', length=0)
    return fig


def mile(a, b):
    counts = a['counts']
    assert counts['n'] == a['profile_gain']['n'] * counts['scenarios']
    assert counts['exact'] - counts['box'] == counts['extra']
    assert sum(b['holdout'].values()) == 640
    rows = sorted((r for r in b['results'] if r['reference_size'].isdigit()),
                  key=lambda r: int(r['reference_size']))
    sizes = [int(r['reference_size']) for r in rows]
    original = next(r for r in b['results'] if r['reference_size'] == 'original2')
    fig, axs = plt.subplots(2, 2, figsize=(175/25.4, 119/25.4), layout='constrained')
    fig.suptitle('MILE: conditional certification and reference sensitivity', fontsize=11, fontweight='bold')
    for ax, label, vals, lim, places in [
        (axs[0, 0], '(a) Fixed-zero coverage', [counts['exact']/counts['n'], counts['box']/counts['n']], 1, 1),
        (axs[0, 1], '(b) Error among certified cases', [counts['exact_wrong']/counts['exact'], counts['box_wrong']/counts['box']], .014, 2),
    ]:
        ax.set_title(label, loc='left', fontweight='bold')
        bars = ax.bar(['Exact', 'Box'], vals, color=[BLUE, ORANGE], width=.54)
        bars[1].set_hatch('//')
        bars[1].set_edgecolor('#924000')
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x()+bar.get_width()/2, v+lim*.025, f'{v:.{places}%}', ha='center', fontsize=8)
        ax.set_ylim(0, lim)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1 if lim < .02 else 0))
        ax.set_ylabel('Certified / evaluation cases' if places == 1 else 'Wrong / certified cases')
    ax = axs[1, 0]
    ax.set_title('(c) Shared decision coverage', loc='left', fontweight='bold')
    ax.plot(sizes, [r['coverage'] for r in rows], 'o-', color=BLUE, label='Nested selections', ms=4)
    ax.plot(2, original['coverage'], marker='D', color=GRAY, ls='none', label='Original pair', ms=4)
    ax.legend(loc='upper left')
    ax.set(ylabel='Invariant case fraction', ylim=(0, .3))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax = axs[1, 1]
    ax.set_title('(d) Conditional BA interval width', loc='left', fontweight='bold')
    ax.plot(sizes, [r['mean_ba_width'] for r in rows], 'o-', color=BLUE, label='Shared', ms=4)
    ax.plot(sizes, [r['mean_independent_ba_width'] for r in rows], 's--', color=ORANGE, label='Independent', ms=4)
    ax.plot(2, original['mean_ba_width'], 'D', color=BLUE, mfc='white', ms=4)
    ax.plot(2, original['mean_independent_ba_width'], 'D', color=ORANGE, mfc='white', ms=4)
    ax.legend(loc='lower left')
    ax.set(ylabel='Mean width (BA units)', ylim=(0, 1.03))
    for ax in axs[1]:
        ax.set_xscale('log', base=2)
        ax.set(xticks=sizes, xticklabels=[str(n) for n in sizes], xlabel='Known-negative references')
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    (a, b), inputs = checked_inputs(args.root)
    args.out.mkdir(parents=True, exist_ok=False)
    meta = {'status': 'publication_candidate_not_manuscript_freeze', 'matplotlib': matplotlib.__version__,
            'inputs': inputs, 'outputs': {}, 'generator_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    with plt.rc_context(STYLE):
        for name, fig in [('shared_threshold_geometry', geometry()), ('mile_certification', mile(a, b))]:
            for ext in ('svg', 'pdf', 'png'):
                path = args.out / f'{name}.{ext}'
                fig.savefig(path, dpi=600)
                meta['outputs'][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
            plt.close(fig)
    (args.out / 'manifest.json').write_text(json.dumps(meta, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
