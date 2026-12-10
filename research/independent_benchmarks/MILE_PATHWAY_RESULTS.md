# Reactome pathway missingness and disconnected rerun — 2026-12-10

Successful run https://github.com/fatsed/osimertinib-dtp-research/actions/runs/48576504843; previous HTTP 403 failure retained in history. Official Reactome version endpoint returned 98 before and after retrieving 97248132 bytes from https://reactome.org/download/current/NCBI2Reactome_All_Levels.txt. Mapping SHA-256 272ca73c16eb285be1698e07c81912335a1d3804e125f789f5160dff150be243; mask plan SHA-256 95e1481df3b8965316e1c241469395b70ba1972402d28fc7c95f6016a42ac8bb. Eligible pathways: 14 for k=7, 7 for k=10, zero for k=20/30. Unsupported levels skipped by locked rule; no unrelated genes added. 180 model-mask scenarios, 121320 repeated profile/model/mask cases. No retraining or target-based selection.

| Model | k | Exact coverage % | Box coverage % | Exact wrong | Shared BA width | Independent BA width |
|---|---:|---:|---:|---:|---:|---:|
| logistic | 7 | 94.05 | 91.11 | 156 | 0.4961 | 0.9745 |
| logistic | 10 | 85.82 | 76.77 | 76 | 0.5069 | 0.9999 |
| linear_svm | 7 | 69.51 | 54.26 | 86 | 0.5329 | 0.9985 |
| linear_svm | 10 | 23.25 | 10.17 | 8 | 0.8058 | 1.0000 |
| nearest_centroid | 7 | 95.85 | 95.36 | 402 | 0.4867 | 0.6407 |
| nearest_centroid | 10 | 92.89 | 91.79 | 285 | 0.4917 | 0.9402 |

Pooled descriptive totals: exact accepted 93291, box 84813; exact wrong 1013, box wrong 812. 540 selected rational-oracle comparisons, zero certified clean-score flips, all 180 shared statuses exact conditional on assumptions. All six groups show greater exact coverage and narrower shared BA bounds than the respective comparator. Repeated profiles are not independent samples; pathways overlap and masks are weighted by the locked sampling design. No causal biological claim. The inherited per-job limitation string "pathway and disconnected-set experiments not included" is stale for these pathway runs: pathway experiments are included, disconnected sets evaluated in separate job. Do not reinterpret other limitations.

Disconnected rerun reproduced prior 120-case aggregate, including 6 false-feasible outer intersections only for artificial point envelope; empirical envelope remains connected, no strict BA tightening in stress cases. Original first successful disconnected run preserved separately. No full-cohort successor scaling claim. No merge. Tracked JSON parsed from logs; original artifacts remain the primary case-level evidence.
