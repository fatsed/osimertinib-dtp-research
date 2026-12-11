# Figure Suite V8 — manuscript artwork candidate

Author requested direct figure correction. V8 supersedes no archived bytes. Six new outputs in the V8 folder, five main and one supplementary. Scientific scope, benchmark values, rational/legacy distinctions and caption denominators are unchanged. All quantitative data are derived from the V6 evidence manifest and checksum-locked V7 CSVs. No private files. No changes to core code or main.

Captions: use the corresponding full captions in FIGURE_SUITE_V6.md, with the following amendments:
- Figure 1: schematic finite score set and connected-reference example; common cutoff shown as interval only for illustration. Formula and decisions follow the rational contract. Labels enter BA only.
- Figure 2: same five weak orders, with lines connecting rank positions solely to guide the eye (not intermediate feasible ranks); shaded columns indicate ties. No continuous attainable score set implied.
- Figure 3: explicit sufficient half-gap condition; failure of gate does not prove disconnection. Same two examples as V6.
- Figure 4: use the full caption in FIGURE_PILOT_V7.md; paired coverage, mean conditional BA endpoints and shared invariant coverage. Unmeasured conditions distinct from zero.
- Figure 5: same evaluation-only counts and separate reference sensitivity cohort as V6; lollipops replace bars, failure strip shows source-full panel mapping. 45 mapped / 55 absent, all three models zero coverage and BA [0,1]; selective error undefined.
- Figure S1: same audited timing/RSS inputs, separate runs and protocol caps; no extrapolation.

Reproduce using pinned matplotlib 3.10.8 / numpy 2.3.5, Liberation Sans and editable package install:
`python tools/plot_publication_suite_v8.py --out local_runs/suite-v8`.
175 mm wide, PDF/SVG and 600 dpi PNG, dimensions and SHA-256 recorded. Final journal placement and author approval not asserted.
