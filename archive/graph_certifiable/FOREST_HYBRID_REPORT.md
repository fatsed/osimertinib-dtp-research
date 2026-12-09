# Forest separation and box feasibility — development experiment

Status: synthetic only; no claim of novelty or biological validation. Code blob hashes were verified against the locally executed scripts.

## Reproduce

From this directory, with Python, NumPy 2.3.5 and SciPy 1.17.0:
- python train_forest.py > benchmark.json
- python test_box_tightness.py > tightness.json
- python hybrid_benchmark.py > hybrid.json

## Exactness condition

Orient each nonzero-weight edge toward its preferred minimum-score order. For a given observed strict order, the independent lower bound is attained if and only if the union of the observed chain and preferred arcs of all unknown edges is acyclic. Any topological ordering is a minimizing witness. Upper bounds follow by negating weights. This argument uses the strict-order completion model, no bounds on missing expression values, simple graph, and exact arithmetic. Finite-precision code is exploratory, not a formally rounded certificate.

The box bounds are exact for every missing set and observed strict order if and only if the preferred orientation has no vertex with both incoming and outgoing nonzero edges. Sufficiency: place missing sources before all observed genes and missing sinks afterward; reverse for the upper bound. Necessity: for a directed path a -> v -> b of length two, hide v alone and observe b before a. The two unknown arcs cannot both attain their individual minima.

This is a derived structural characterization, not an established novel theorem. Tree min-sum, topological sorting, gene-pair classifiers and linear ordering are prior art. See https://doi.org/10.1016/j.jcss.2026.103777 and https://doi.org/10.1186/s43556-025-00263-w .

## Verification and negative results

100 random five-vertex graphs, 54 with no mixed vertex and 46 with mixed vertices. All 18,000 observed-order/mask checks (one or two missing vertices) matched exhaustive enumeration for minimum and witness. Box-tightness classification matched the theorem for all 100 graphs. 600 additional ten-vertex forest oracle comparisons: 405 box fast paths, 195 DP fallbacks; all scores matched.

Small six-gene training problems, same objective for exhaustive and DP (tolerance 1e-7):
| Seed | Objective | Enumeration ms | DP ms |
|---|---:|---:|---:|
|4201|0.858333333333|268.33|35.24|
|4202|0.983333333333|289.67|43.64|
|4203|0.983333333333|170.27|21.99|

Larger synthetic benchmark: 24 genes, 23 training-only maximum spanning tree edges, 72 training and 80 test samples per seed, three seeds, 6 missing genes per mask, 3 train masks and 8 test masks per sample, rho=0.5 for robust methods, L1=0.025. All methods evaluated with the exact forest oracle.
| Seed | Method | Accuracy | Coverage | Selective error | Correct coverage | Objective |
|---|---|---:|---:|---:|---:|---:|
|4211|ERM|0.8625|0.3640625|0.06437768|0.340625|0.05833333|
|4211|Box|0.9125|0.4140625|0.04150943|0.396875|0.73067595|
|4211|DP|0.9125|0.4140625|0.04150943|0.396875|0.73067595|
|4212|ERM|0.9375|0.3625|0.02155172|0.3546875|0.05970588|
|4212|Box|0.9875|0.3078125|0.00507614|0.30625|0.76789598|
|4212|DP|0.9875|0.3078125|0.00507614|0.30625|0.76789598|
|4213|ERM|0.8375|0.4296875|0.14545455|0.3671875|0.06055556|
|4213|Box|0.925|0.3296875|0.01895735|0.3234375|0.75415187|
|4213|DP|0.925|0.3296875|0.01895735|0.3234375|0.75415187|

All six fitted robust models had zero mixed vertices at weight tolerance 1e-8 (13,15,13 active edges in each set of three). Thus the more complicated uncertainty model did not show a learning advantage. ERM actually had higher correct coverage averaged over seeds (0.35417 vs 0.34219), despite lower clean accuracy and higher selective error.

## Hybrid training replay

| Seed | Pure DP s | Hybrid s | Fast path calls | DP calls |
|---|---:|---:|---:|---:|
|4211|0.4180|0.3369|1099|629|
|4212|0.4550|0.2767|1252|476|
|4213|0.5062|0.2339|1122|390|

Same optimization objective and recorded accuracy/coverage. Timings are single runs, environment dependent. Hybrid is still slower than the direct box LP when the box formulation is tight. No real expression data or independent biological cohort was used.

## Limits and gate

No more tuning on these synthetic seeds or repeatedly inspected GSE193258 folds to claim superiority. For a general graph with a cycle in the preferred-order graph and a cyclic missing-induced undirected graph, the present hybrid raises rather than solving the unsupported exact problem. Fast path assumes validated input; tie-aware expression semantics and certified numerical rounding remain unimplemented. The dense LP construction and three fixed seeds are not large-scale benchmarking. Next: establish prior art and examine whether genuinely independent osimertinib cohorts contain informative stable mixed-direction relations, compare with MetaKTSP and constrained pairwise regression, and stop the method if there is no material benefit. MetaKTSP: https://academic.oup.com/bioinformatics/article/32/13/1966/1743805 . Manuscript and main branch unchanged.
