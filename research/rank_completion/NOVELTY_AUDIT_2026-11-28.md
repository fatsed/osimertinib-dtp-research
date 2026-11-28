# Novelty audit and transfer diagnostics — 28 November 2026

**Status: methodological development, not novelty confirmation.** Existing graph stop decision, original DP, model recipe and all results remain unchanged. No new real raw-data experiment was run: connector returned empty base64 for the 8,364,455-byte source and 52,418,560-byte target; blob text decoding failed, and execution container could not resolve GitHub or NCBI. Manuscript DOCX was not accessible. The 100-gene model in this branch is a reconstructed recipe, not a historical frozen artifact replay.

## Prior art and decision
- Sidney (1975), sequencing with precedence constraints: https://doi.org/10.1287/opre.23.2.283 ; Lawler (1978), series-parallel weighted completion time: https://www.sciencedirect.com/science/article/pii/S0167506008703236 . Do not claim new scheduling theory.
- Rank-based learning for small omics datasets and missing values (2025): https://doi.org/10.1093/bib/bbaf666 . Pairwise rank concordance excludes missing comparisons; not the same frozen affine rank-completion objective.
- MetaKTSP cross-study omics prediction (2016): https://academic.oup.com/bioinformatics/article/32/13/1966/1743805 .
- A primer on linear classification with missing data (AISTATS 2025): https://proceedings.mlr.press/v258/lobo25a.html .
- Interval-Based AUC (iAUC), preprint 4 February 2026: https://arxiv.org/abs/2602.04775 . Do not claim interval AUC itself as new.
- High AUROC can mask decision failure (2026): https://doi.org/10.1371/journal.pone.0357585 . Do not claim the general phenomenon as new.
- PanDTP-12, 2026: https://doi.org/10.3389/fbinf.2026.1882238 . Uses GSE255958 for parental vs DTP validation; not an acute-specific guarantee.
- Four-gene TKI persister signature, 2026: https://pmc.ncbi.nlm.nih.gov/articles/PMC13613113/ . ML selection, time-course GSE193258, laboratory validation; do not claim first DTP signature.

## Exact oracle, independent derivation
For fixed observed tie blocks, define prefix sizes A_i and prefix weight sums C_i, including A_0=C_0=0. Start with all missing genes in decreasing weight order before all observed blocks. Moving a missing weight t past a prefix changes the unnormalized objective by A_i*t-C_i. Each missing weight can independently minimize this expression over prefixes: as t decreases, the rightmost minimizing prefix index is nondecreasing (monotone slopes). Thus placements coexist. Evaluate via the lower convex hull of (A_i,-C_i) and a monotone scan. Upper bound by negating weights. The strict-refinement argument in the original README handles possible new ties. Total sorting time O(p log p), workspace O(p); after grouping and sorting, hull/scan O(p). This is an alternative classical optimization specialization, not a new general scheduling algorithm. Float arithmetic is not formally rounded.

## Transfer audit
For independent per-sample completion sets, attainable score extrema L_i,U_i suffice for sharp empirical AUC and fixed-threshold BA extrema: assign each positive its minimum and each negative its maximum for the lower bound; reverse for upper bound. The same assignment simultaneously extremizes all pairwise wins, with half-credit for equality. This is not a sampling confidence interval. The threshold set giving perfect classification for every completion is [max_negative U_i, min_positive L_i), empty if the endpoints are reversed or equal, for positive iff score > threshold. It is label-dependent and diagnostic only, never used for target calibration. Box intervals provide outer rather than necessarily sharp bounds; abstention uses strict inequalities and tolerance separately. No certification against changing observed order, dose/time effects, or target biological accuracy.

## Executed checks
Local Python: 1,230 randomly generated cases compared against a transcription of the existing DP, 80 exhaustive six-gene rank cases with ties and 250 exhaustive cohort metric cases; all passed. Max absolute difference between implementations 1.2789769243681803e-13. One illustrative run: 100-gene 300 cases DP 0.337 s, hull 0.039 s; 500-gene 30 cases DP 0.635 s, hull 0.013 s. Single-run timing, generated inputs only, not biological validation.

Historical REAL score reanalysis (different 500-gene Acute/DTP LR, not protected model): source file https://github.com/fatsed/osimertinib-response-ml/blob/main/results/cross_study_threshold_stress_test.json ; blob c02fa442a4988f751f60fa3725b80670a69f9a12. PC9 excluded: 6 target samples, AUC 1, BA 0.5, DTP recall 0/3, diagnostic threshold interval [-4.051067460643152,-1.7223414379333302). PC9 included: AUC 1, BA 1, DTP recall 3/3, interval [-3.1390617411214756,0.7088204601828474). Both are previously inspected; the original pipeline used target-informed gene intersection. No new validation, no target fitting.

## Run locally
From research/rank_completion:
    python test_audit.py
    python external_gate.py PATH_TO_SOURCE NEW_TRANSFER.json --target PATH_TO_TARGET
    python completion_transfer_audit.py NEW_TRANSFER.json NEW_AUDIT.json
    python completion_transfer_audit.py PATH_TO_HISTORICAL_JSON NEW_HISTORICAL_AUDIT.json --historical

The existing external gate is unchanged and still uses DP, not the faster reference implementation. Verify raw hashes and metadata before use. Report exact/box coverage and wrong accepted counts separately for DTP vs Acute and DTP vs Control; keep negative results. If actual missingness has little effect or all DTP remain robustly wrong, do not claim improved cross-study prediction. A robustly wrong decision is still a stable decision.

## Contribution gate
Candidate: an exact, completion-aware evaluation framework for frozen dual-contrast/protected transcriptomic models, with explicit separation of missing-feature decision invariance, discrimination and threshold transfer. Current evidence supports an exploratory methods/robustness study only; it does not establish a new ML algorithm or independent generalization. New data with crossed exposure duration and state, or independent perturbations matched on time, are needed to isolate DTP-specific biology. No manuscript edits justified by the new algorithmic checks alone.
