# Exact rank-completion certificate for the existing contrast-protected classifier

Retrospective development, not an independent validation or a proven novel algorithm. Preserve main and all previous negative results. Reconstructed the manuscript's training recipe (not an exact frozen-artifact replay); 33/36 full-data correct, 12/12 DTP, three Acute false positives. Raw input GSE193258 supplement SHA256 c4bd1b3d7e158783347a7b678df70bec2c590728a59486d67fcb3a8e21750949.

## Reproduce
From this directory: python evaluate.py PATH_TO_GSE193258_RNAseq_log2TPM_abundance.tsv.gz NEW_RESULTS.json
Requires numpy, scipy, pandas, scikit-learn. The script includes 120 enumeration checks on six-gene integer-weight examples with ties and two missing genes. All passed. Results store sample-level predictions and mask indices (RNG reconstructible), not raw data.

## Derivation
Write the original classifier as f(r) = beta^T P^T S^{-1}(r-mu)+b, where S is diagonal scale and P is the symmetric protected transform (equivalently row-vector form (r-mu)^T S^{-1}P beta + b). Thus effective column weight is S^{-1}P beta, with intercept adjusted for centering. All ranks use average ranks divided by panel size. For unknown expression values, observed tie blocks are preserved. Any completion tying missing values with an observed block is the average score of strict block refinements: uniformly permute the observed block as one unit and missing singleton units within the tied group. Each cross-unit comparison is equally likely in either direction, while observed within-block ties remain. Thus an extremum is attainable without new ties. For fixed slots of missing genes the exchange argument places their weights in decreasing order to minimize the weighted sum of ranks. Observed blocks are kept in order, and each contributes its weight sum times its average rank. DP interleaves these two sequences: state (i,j), after i observed blocks and j missing singletons. Append next block or next missing singleton, taking the minimum. Max follows by negating weights. With grouped inputs, O(m k + m + k log k) time and O(k) DP workspace; sorting/grouping and preprocessing costs extra (the current grouping code scans the panel for each observed block). No forest assumption. The theorem is in real arithmetic; numerical implementation uses tolerance, not directed-rounding formal certification.

## Actual results
Four LOCO fits; 20 random masks per sample per deletion count. 720 correlated checks per count; 36 biological observations total, previously inspected. Same frozen-within-fold classifier and masks for both certificates and imputation. No tuning on masked outcomes.
| Missing | Exact coverage | Box coverage | Exact DTP correct coverage | Box DTP correct coverage | Mean rank imputation error | Imputation flips |
|---|---:|---:|---:|---:|---:|---:|
|7|.3152778|.2194444|.825|.6583333|.0972222|26|
|10|.2194444|.1291667|.6458333|.3875|.1013889|31|
|20|.0333333|0|.1|0|.1097222|43|
|30|0|0|0|0|.1430556|83|

No errors or flips among accepted exact/box decisions (undefined error if none accepted). This is not equal-coverage performance comparison against forced imputation. At 7 missing genes exact accepted counts by line H1975 57/180, HCC2935 62/180, HCC827 61/180, PC9 47/180; box 10,59,56,33 respectively. All accepted predictions correct on these inspected data. Exact and box total bound computation times across masks ~6.76s and .385s respectively in this run; exact tighter but slower. Coverage collapses at 30 missing genes. No inference on real study shift or causal DTP specificity; Acute and DTP differ in duration. GSE255958 actual missing panel and measurement shift remain untested.

## Novelty boundary
Weighted completion time with precedence constraints and rank aggregation are established fields: Sidney 1975 https://doi.org/10.1287/opre.23.2.283 ; BiGER 2026 https://doi.org/10.1038/s41467-026-72758-1 ; What to Expect of Classifiers? https://www.ijcai.org/Proceedings/2019/377 . The DP is a two-chain interleaving problem, not a claim of original scheduling theory. Candidate contribution is exact completion-aware decision layer for within-sample rank-based protected transcriptomic models and an empirical distinction between feature-completion uncertainty and broader study shift. Needs closer novelty audit and comparison with relevant exact algorithms. Do not claim generalization or superiority based on correlated masks, or use this layer to silently correct thresholds. Next immediate test: frozen source PC9-excluded model on the actual GSE255958 9-sample subset; separate retrospective stress test, no target fitting. 
