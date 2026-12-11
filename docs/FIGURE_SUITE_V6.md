# V6 figure architecture — review candidate, not scientific freeze

Baseline V5 a222fcd6815f4c8af4a498cd9affa0b89c78c70f. All six V5 PNGs inspected directly. Preserve every historical export. No private data, model changes, refitting or new experiments.

| Main / supplement | Figure | Scope and design |
|---|---|---|
| 1 | methodological_framework | C1/C2; frozen formula, incomplete rank geometry, reference intersection, independent decision and BA outputs. Schematic positions are not measured data. |
| 2 | rank_completion_mechanism | C2; rank positions show shared constraints and new ties; distinguish attainable discrete set, attained extrema and pairwise outer bound. |
| 3 | shared_threshold_geometry | C1; explicitly separate strict intervals, midpoint tie, connected union and narrow disconnected union. Preserve false-feasibility counterexample. |
| 4 | matched_benchmark | C3; matched coverage, conditional width and invariant coverage; report wrong accepted counts in caption, preserve failure regimes. |
| 5 | mile_certification | C3; controlled missingness and reference sensitivity plus separate platform-failure strip. |
| S1 | scalability_memory | C2; preserve existing checked plot; caps are protocol limits, not measured failures. |

## Captions (provisional numbering)

1. Frozen affine average-rank classifier and conditional certification. Missing values admit compatible weak orders; the finite attained score set has extrema L_i and U_i. Known-negative target references and assumed source envelope [a,b] define T_r, and independent reference completions permit their intersection T. Geometry is schematic, not an experiment. For the rational contract, U_i <= min(T) certifies negative and L_i > max(T) certifies positive for a nonempty feasible T; otherwise abstention. Labels enter empirical BA only, not cutoff fitting or decisions. A nonempty outer-only interval does not prove feasibility, and its bounds are conditional on feasible completions. Empty outer intersection proves infeasibility. Fixed-cutoff analyses need no references.

2. Synthetic p=3, w=(2,0,1), observed A=0 < B=1, C missing, zero intercept. All five compatible weak orders (including ties) are represented; horizontal marker offsets only separate overlapping symbols. Scores 5/3, 3/2, 4/3, 3/2, 5/3. Exact extrema [4/3,5/3] do not imply a continuous attainable set. Independent pairwise box [4/3,2]; its upper endpoint would require C<A and B<C, impossible given A<B. Independent weak-order enumeration and rational rank_bounds are checked at render time.

3. Synthetic p=2, w=(1,0), x=(0,missing), source envelope [0,1/4]: strict scores 1/2 and 1, tied score 3/4. Tie creates touching intervals, so the union is connected. Width 1/10 leaves three components. The sufficient half-gap gate is not necessary; failing it is not proof of disconnectedness. With w=(-2,-2,-1), references (0,0,missing) and (0,1,0), point envelope [0,0], attainable sets {-11/3,-10/3,-3} and {-7/2} have empty exact intersection despite nonempty outer intersection. Cross denotes a spurious outer candidate, not a feasible threshold.

4. Retrospective Osimertinib and original-split Khan matched archived float evaluation. Exact denotes attained score extrema, not rational-machine-exact archived arithmetic. Fixed coverage denominator 720 and 2400 repeated cases per missing count respectively. Shared: Osimertinib 4 clean cohorts of 7 evaluation specimens and 200 cohorts of 7 at k=7,10,20; Khan 120 cohorts of 18 at k=7,10,20,30. Repeated masks are not independent specimens. Khan k=7: exact 2212/2400 accepted (16 wrong), box 2165/2400 (11 wrong); at k=10 wrong counts 1 and 0. Osimertinib fixed coverage zero at k=30; shared zero at k=20 with BA [0,1]. Khan shared zero at k=30. Invariance is not correctness. Width is deterministic conditional BA enclosure, not a confidence interval.

5. MILE identifier-level evaluation-only controlled missingness: 672 profiles, 1620 scenarios, 1088640 repeated cases. Exact 570332 accepted (5811 wrong); box 490767 (4559 wrong). Coverage and error among accepted use distinct denominators. Separate reference sensitivity: common 640-profile holdout, 68040 configurations, nested sizes 1–32 and original pair marked with diamonds. Platform-missingness strip is a separate source-full panel audit (45/100 mapped, 55 absent), all three models zero fixed/shared coverage and BA [0,1]; selective error undefined. No patient/center independence or clinical validation.

S1. Median runtime and maximum incremental RSS in separate audited runs. Six numerical implementations, not different trained classifiers. Protocol caps terminate series; no extrapolation. See SCALABILITY_RESULTS.md and RSS_AUDIT_RESULTS.md for protocol.

Reproduce: install pinned research environment and run `python tools/plot_publication_suite_v6.py --out local_runs/suite-v6`. PDF/SVG/600 dpi PNG, 175 mm width, source/output SHA-256 manifest. Render/visual print review and final CI are required before approval. V5 unchanged. Issues #12 #20 #21 remain open.
