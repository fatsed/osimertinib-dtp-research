# Exploratory robust training experiment — 2026-11-28

Status: synthetic feasibility and negative results, not an established novel method. No biological expression matrix was downloaded or used. Direct GEO FTP HTTPS download failed with DNS resolution error in the execution environment. Existing manuscript and main branch were not modified.

## Reproduce

```sh
python research/graph_certifiable/robust_order_learning.py > robust_order_results.json
python research/graph_certifiable/robust_order_tradeoff.py > robust_order_tradeoff_results.json
```

Requires NumPy and SciPy (HiGHS linear programming). Seven simulated genes, 21 pair features, 72 training samples and 80 held-out samples per seed. Four randomly selected two-gene deletion masks per training sample; all 21 masks evaluated per held-out sample. Three seeds per experiment. Fixed L1 regularization 0.025. Exact training uses enumeration-based constraint generation, not the earlier forest DP; this prototype does not scale to large panels. The clean and robust hinge losses are mixed in the second experiment. All methods are evaluated with the same exact completion certificate; numerical tolerance 1e-7, no formal floating-point interval certification. Repeated masks are not independent samples.

## Recorded executed results (means across three seeds)

First seeds 2718, 31415, 20261128:

| Model | Clean accuracy | Exact coverage | Mean mask worst hinge |
|---|---:|---:|---:|
| ERM | 0.8791667 | 0.1444444 | 2.0058532 |
| Box | 0.5000000 | 1.0000000 | 1.0000000 |
| Exact | 0.5000000 | 1.0000000 | 1.0000000 |

Robust models collapsed to constant-class decisions (selective error 0.5 in all three seeds). This is a negative result: coverage alone is misleading.

Second seeds 577, 809, 1619 (exploratory follow-up):

| Model | Clean accuracy | Exact coverage | Pooled selective error |
|---|---:|---:|---:|
| ERM | 0.8500000 | 0.3996032 | 0.1444886 |
| Box 0.25 | 0.8791667 | 0.2712302 | 0.0833943 |
| Exact 0.25 | 0.8750000 | 0.2579365 | 0.0807692 |
| Box 0.50 | 0.8833333 | 0.2069444 | 0.0508150 |
| Exact 0.50 | 0.8833333 | 0.2130952 | 0.0353818 |
| Box 0.75 | 0.5000000 | 1.0000000 | 0.5000000 |
| Exact 0.75 | 0.5000000 | 1.0000000 | 0.5000000 |

No uniform advantage or statistically established superiority. Do not select rho=0.5 based on these test outcomes for confirmatory reporting.

## Relation to current manuscript

The manuscript reports protected DTP-versus-rest LOCO BA 0.938, 12/12 DTP detections, but GSE255958 BA 0.5 and 0/3 DTP detections despite ROC-AUC 1.0. Missing gene imputation and rank reference changes are methodological issues, not the sole proven cause of this failure. A completion certificate guarantees invariance of a fixed model score only, not accuracy under biological or study shift.

Prior art to audit: Stempfle et al. ICML 2025 https://proceedings.mlr.press/v267/stempfle25a.html ; NIFty 2026 https://pubmed.ncbi.nlm.nih.gov/41959525/ . Robust hinge, linear programming, pairwise order and constraint generation are known ideas; novelty is not established. Next gate: compare at matched risk/coverage, replace enumeration with a witness-returning DP, investigate feasibility and avoid further tuning on previously inspected source folds. Data accession GSE193258 https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE193258 ; independently verify eligible larger cohorts before real-data claims.
