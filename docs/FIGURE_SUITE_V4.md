# Six-figure candidate suite (v4)

Version 3 rendered successfully and all four PNGs were visually inspected. MILE panels a–c and both scalability panels had overlapping centered and left titles. V4 clears duplicate titles, asserts no axes carries more than one title, and preserves V3 originals and numeric data. All exports remain candidates.

## Methodological framework (proposed main)

A schematic of the fixed affine model and reference-assisted certification contract, not a learned architecture or a claim all benchmarks use one training recipe. Source-only fitting freezes the ordered panel, weights and intercept and defines an assumed reference envelope. These fixed quantities are used in both evaluation and target-reference score calculations. Attained bounds and the shared reference cutoff set support conditional decisions and BA; evaluation labels are used for BA, not threshold selection. For the public interval solver, empty outer intersection means infeasible, all reference half-gap tests passing means exact if nonempty, otherwise outer-only. Outer-only does not establish feasibility; the bounds are conditional on feasible completions. No valid certificate for infeasible. Research-only disconnected algorithms are described separately. Fixed-cutoff experiments do not require reference calibration.

## Exact rank-completion mechanism (proposed main)

Synthetic example from PRIMARY_FULLTEXT_COMPARISON_2026-12-10.md: p=3, weights (2,0,1), observations A=0,B=1,C missing, zero intercept. All five weak-order completions are shown. Average ranks retain observed order and allow new ties. Exact rational scores are 5/3,3/2,4/3,3/2,5/3; the attained extrema are [4/3,5/3]. Independent pairwise maximization yields upper bound 2, which is unattainable because it requires C below A and above B simultaneously. The dashed extension only illustrates outer upper bound slack, not the full box interval or a continuous exact score set. The example is checked against independent weak-order enumeration and the public rational rank_bounds. Not a biological observation or new benchmark.

## Reproduction

    python -m pip install --no-deps -e .
    python tools/plot_publication_suite_v4.py --out local_runs/suite-v4

Use existing Matplotlib 3.10.8 / Liberation Sans environment. The builder verifies V3 evidence/code hashes, records additional proof/API/source hashes, and exports six PDF/SVG/600 dpi PNG files with output manifest. Scientific captions for the other four remain in the previous candidate documents. No current manuscript numbering, final style approval, license or main merge implied.
