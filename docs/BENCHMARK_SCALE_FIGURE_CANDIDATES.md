# Matched benchmark and scalability publication candidates

These figures reorganize verified archived evidence; no classifier, mask, input data or previous result is changed. They supplement the geometry and MILE candidates. Proposed placement is subject to the current manuscript and journal layout.

## Matched benchmark

(a,b) Retrospective Osimertinib LOCO, fixed 100-gene panel. Fixed-cutoff comparisons use 720 repeated profile-mask cases per missing count across 36 profiles; the separate reference-assisted analysis excludes two known controls per line and evaluates seven profiles per cohort (4 cohorts at k=0, 200 at each of k=7,10,20). (c,d) Khan original split (63 training, 20 test profiles), four one-vs-rest tasks: 2,400 repeated cases at each missing count for fixed cutoff; 120 reference-assisted cohorts (2,160 evaluation cases). Panels are separate protocols, not a pooled population comparison. Exact denotes mathematically attained extrema evaluated by the historical floating solver, not exact rational arithmetic of every plotted case. Certification coverage is not classification accuracy. Width is mean conditional upper BA minus mean conditional lower BA, in percentage points; shared and independent cutoffs are uncertainty models, not two trained classifiers. The CSV tables preserve both BA endpoints, accepted and wrong counts, denominators and conditional widths. Missing independent acceptance entries are unreported, not zero. Do not treat mask repetitions as independent biological observations or BA bounds as statistical confidence intervals.

## Scalability and memory

(a) Median single-case runtime by panel size from the synthetic scalability audit, 30 inputs per reported method-size cell. (b) Maximum incremental resident memory (MiB) after baseline reset in a separate isolated RSS audit, six inputs per reported cell. The reset control passed. These are empirical implementation measurements from separate runners, not mathematical complexity bounds; DP and box size limits reflect protocol caps, not measured failures. Box uses an explicit pair array; this does not establish a memory lower bound for all relaxations. Float hull, chain and DP are not machine-exact certificates; scaled integer and Fraction agree on the tested synthetic cases. No claim of new scheduling theory or general performance superiority.

## Reproduction

From repository root, install Matplotlib 3.10.8 and run:

```bash
python tools/plot_benchmark_scale.py --out local_runs/benchmark-scale-candidates
```

Source hashes and output hashes are recorded. Original replay and log-derived scale aggregates remain unchanged. Exports are 175 mm wide, PDF/SVG vector and 600 dpi PNG, with machine-readable CSVs. No new manuscript table numbering or final release is authorized.
