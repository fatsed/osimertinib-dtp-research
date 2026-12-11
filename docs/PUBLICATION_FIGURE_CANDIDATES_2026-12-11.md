# Publication figure candidates — 2026-12-11

This is an initial figure integration, not a manuscript freeze. No model, data, historical artifact or benchmark is replaced. The four verified-replay PNGs and fourteen legacy PNGs were visually reviewed, along with the historical rank-space SVG source. The three output formats of each replay diagnostic are one figure, not separate scientific figures.

## Figures reviewed

- rank_completion: readable axes and color/marker redundancy; combine source certification and width with matched cross-benchmark results, clarify repeated masks and floating legacy evaluation.
- shared_threshold: upper bounds almost coincide at 1; present interval width and decision coverage as well, not only mean lower bound.
- target_alias: retain failure of the zero cutoff and the raw/reconciled contrast; clarify intervals are deterministic score extrema, not confidence intervals. Retrospective target only.
- khan_benchmark: retain conditional coverage and BA comparisons, but show both BA endpoints or width for a fair comparison. No lower-bound-only superiority claim.
- Historical PCA/QC, time-course, contrast and domain-generalization diagnostics: supplemental or archive only. Preserve PC9 failures and all original bytes. The file dcsl_stage34_source_only_nested_loco_dtp_recall.png visibly says Stage 32; reconcile its generating source and data before reuse, do not silently retitle archived evidence. Some legacy legends depend on color alone, labels overlap on the time-course PCA, and axes/typography differ from the current figure standard.
- No final comparison to the current manuscript artwork or Table 5–8 claims is possible until the author-supplied current draft and original evidence are available.

## New candidate artwork

Reproduce using the existing environment:

```bash
python tools/plot_publication_candidate.py --out local_runs/publication-candidates
```

Outputs: SVG with editable text, PDF with embedded fonts, and 600-dpi PNG, 175 mm wide. The builder checks the exact Git blob hashes of both MILE aggregate inputs and records SHA-256 input/output hashes and Matplotlib version. Local rendering and PDF visual inspection passed with Matplotlib 3.10.8. CI renders a fresh copy; the output checksums are run-specific (PDF/SVG metadata may differ). No benchmark rerun and no private files required.

### Shared threshold geometry — proposed main figure

**Caption.** Exact feasible threshold sets under tied rank completions (synthetic examples, not biological data). (a) For weights (1,0), observed vector (0,missing), intercept zero and normalized average ranks, exhaustive weak-order enumeration yields scores {1/2,3/4,1}. With reference envelope [0,1/4], the three intervals touch and their union is connected; width 1/10 leaves three disconnected components. The dashed enclosing hull includes unattainable cutoffs. (b) Weights (-2,-2,-1), references (0,0,missing) and (0,1,0), intercept zero and a point envelope [0,0]. The first feasible set is {-11/3,-10/3,-3}; the second is {-7/2}. The true intersection is empty even though the intersection of their outer hulls contains -7/2. Solid markers indicate exact attained points or closed interval endpoints.

### MILE certification — proposed main figure, possibly split for venue size

**Caption.** Descriptive conditional certification trade-offs in the MILE identifier-level benchmark. (a) Exact and box fixed-zero coverage, 570,332/1,088,640 versus 490,767/1,088,640 repeated profile-mask-model cases; 672 evaluation profiles and 1,620 scenarios. (b) Wrong certified cases divided by certified cases, 5,811/570,332 versus 4,559/490,767; increased coverage is not a claim of decreased selective error or improved prediction accuracy. (c,d) Separate reference-sensitivity audit on a common 640-profile holdout, 68,040 repeated scenario/reference-set configurations. Lines represent sizes 1–32 with nested selections; diamonds at size 2 are the original pair (hollow diamonds in d). Shared invariant coverage remains low and BA intervals remain wide. Widths are deterministic conditional bounds, not confidence intervals. The full source-only panel with 55/100 absent features has zero certification and BA [0,1] and must be reported separately. No patient/center independence, clinical validation, or population inference is asserted.

## Proposed manuscript allocation

Main: methodology/rank-completion workflow; tie-aware shared threshold geometry; matched Osimertinib/Khan coverage and conditional BA; MILE certification and reference sensitivity; runtime and memory tradeoff if central. Supplement: detailed mask/model strata, full negative/alias results, disconnected stress, data provenance and legacy predictive diagnostics used to explain study evolution. Preserve all historical artifacts. Actual numbering and final placement depend on the current manuscript and journal layout.

Do not interpret conditional BA as statistical confidence intervals. No claim of a new benchmark, new mathematical theorem, or model superiority. #21 remains open.
