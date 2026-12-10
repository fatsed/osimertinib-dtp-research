# First controlled missingness results — 2026-12-10

Run https://github.com/fatsed/osimertinib-dtp-research/actions/runs/48569091513, code ee022db0b17db978d33b324b67faf94cbe1d3033. All four jobs succeeded. Frozen model SHA and source-only mask plan verified in jobs. 970560 repeated specimen/model/mask score cases across 1,440 scenarios, not independent biological observations. All score cases checked for clean-score and exact-within-box containment and fixed-zero clean-decision preservation. 4,320 selected rank endpoint oracle comparisons (three specimens per scenario); reference gap comparisons and cohort BA checks passed. All 1,440 shared status exact under the stated independent completion and source envelope assumptions. No patient-level or biological transport claim.

Totals (pooled descriptive, unequal model/family difficulty): exact accepted 478746; box accepted 407351; exact wrong relative to labels 4798; box wrong 3747; certified full-data flips 0. Zero flips is not zero classification error. Selective error undefined when no accepted specimens. Exact certificates are at least as numerous as box certificates in every aggregate. No claim of statistical significance or speedup. Reference-assisted BA interval width comparison uses the same outer cutoff. High/low expression masks use source mean normalized within-panel ranks, not target expression or literal low absolute abundance. Weight masks are stochastic, not worst-case optimized.

| Model | Mask | k | Exact coverage % | Box coverage % | Exact wrong | Shared BA mean width | Independent mean width |
|---|---|---:|---:|---:|---:|---:|---:|
| linear_svm | random | 7 | 78.46 | 62.14 | 93 | 0.5072 | 0.9990 |
| linear_svm | random | 10 | 55.96 | 25.91 | 49 | 0.5735 | 1.0000 |
| linear_svm | random | 20 | 0.79 | 0.00 | 0 | 0.9930 | 1.0000 |
| linear_svm | random | 30 | 0.00 | 0.00 | 0 | 1.0000 | 1.0000 |
| linear_svm | weight | 7 | 57.88 | 46.44 | 47 | 0.5651 | 0.9999 |
| linear_svm | weight | 10 | 12.02 | 5.27 | 4 | 0.9018 | 1.0000 |
| linear_svm | weight | 20 | 0.00 | 0.00 | 0 | 1.0000 | 1.0000 |
| linear_svm | weight | 30 | 0.00 | 0.00 | 0 | 1.0000 | 1.0000 |
| linear_svm | low_expression | 7 | 76.70 | 59.89 | 93 | 0.5205 | 0.9960 |
| linear_svm | low_expression | 10 | 54.84 | 22.64 | 49 | 0.5880 | 1.0000 |
| linear_svm | low_expression | 20 | 1.18 | 0.00 | 0 | 0.9896 | 1.0000 |
| linear_svm | low_expression | 30 | 0.00 | 0.00 | 0 | 1.0000 | 1.0000 |
| linear_svm | high_expression | 7 | 78.49 | 63.39 | 95 | 0.5108 | 0.9988 |
| linear_svm | high_expression | 10 | 47.50 | 20.72 | 35 | 0.6323 | 1.0000 |
| linear_svm | high_expression | 20 | 0.59 | 0.00 | 0 | 0.9954 | 1.0000 |
| linear_svm | high_expression | 30 | 0.00 | 0.00 | 0 | 1.0000 | 1.0000 |
| nearest_centroid | random | 7 | 96.09 | 95.63 | 399 | 0.4863 | 0.6228 |
| nearest_centroid | random | 10 | 93.64 | 92.44 | 304 | 0.4903 | 0.8739 |
| nearest_centroid | random | 20 | 73.45 | 67.11 | 104 | 0.5463 | 1.0000 |
| nearest_centroid | random | 30 | 17.73 | 1.95 | 26 | 0.9906 | 1.0000 |
| nearest_centroid | weight | 7 | 95.89 | 95.55 | 392 | 0.4866 | 0.6393 |
| nearest_centroid | weight | 10 | 92.94 | 91.92 | 276 | 0.4919 | 0.9334 |
| nearest_centroid | weight | 20 | 69.99 | 64.17 | 97 | 0.5576 | 1.0000 |
| nearest_centroid | weight | 30 | 8.71 | 0.23 | 14 | 0.9993 | 1.0000 |
| nearest_centroid | low_expression | 7 | 96.06 | 95.64 | 395 | 0.4864 | 0.6166 |
| nearest_centroid | low_expression | 10 | 93.58 | 92.38 | 309 | 0.4904 | 0.8681 |
| nearest_centroid | low_expression | 20 | 77.70 | 72.09 | 115 | 0.5375 | 1.0000 |
| nearest_centroid | low_expression | 30 | 24.12 | 5.46 | 29 | 0.9500 | 1.0000 |
| nearest_centroid | high_expression | 7 | 96.14 | 95.71 | 411 | 0.4861 | 0.6235 |
| nearest_centroid | high_expression | 10 | 93.56 | 92.52 | 284 | 0.4912 | 0.9183 |
| nearest_centroid | high_expression | 20 | 73.43 | 66.88 | 105 | 0.5435 | 1.0000 |
| nearest_centroid | high_expression | 30 | 13.15 | 1.57 | 18 | 0.9937 | 1.0000 |
| logistic | random | 7 | 94.97 | 91.91 | 183 | 0.4943 | 0.9475 |
| logistic | random | 10 | 90.34 | 82.25 | 109 | 0.5002 | 0.9989 |
| logistic | random | 20 | 22.17 | 0.92 | 9 | 0.8408 | 1.0000 |
| logistic | random | 30 | 0.11 | 0.00 | 0 | 0.9995 | 1.0000 |
| logistic | weight | 7 | 90.10 | 87.94 | 109 | 0.5005 | 0.9988 |
| logistic | weight | 10 | 73.51 | 66.29 | 50 | 0.5274 | 1.0000 |
| logistic | weight | 20 | 0.40 | 0.00 | 0 | 0.9968 | 1.0000 |
| logistic | weight | 30 | 0.00 | 0.00 | 0 | 1.0000 | 1.0000 |
| logistic | low_expression | 7 | 94.17 | 91.35 | 185 | 0.4949 | 0.9484 |
| logistic | low_expression | 10 | 88.14 | 80.10 | 99 | 0.5024 | 0.9977 |
| logistic | low_expression | 20 | 18.99 | 0.58 | 9 | 0.8501 | 1.0000 |
| logistic | low_expression | 30 | 0.00 | 0.00 | 0 | 1.0000 | 1.0000 |
| logistic | high_expression | 7 | 94.99 | 92.43 | 181 | 0.4943 | 0.9437 |
| logistic | high_expression | 10 | 90.14 | 82.01 | 109 | 0.5006 | 0.9987 |
| logistic | high_expression | 20 | 29.07 | 1.14 | 12 | 0.7781 | 1.0000 |
| logistic | high_expression | 30 | 0.00 | 0.00 | 0 | 1.0000 | 1.0000 |

All severe-missingness failures retained. Real platform 55-gene missingness result remains separate. Single-call Python heap diagnostic is not scalability, and elapsed time includes checks. Pathway missingness, direct disconnected-set comparison, scaling and final novelty audit outstanding. Do not merge yet. Original score CSV gzip, scenario summaries, mask plan retained as Actions artifacts; this tracked JSON is log-derived, not artifact-byte-identical.
