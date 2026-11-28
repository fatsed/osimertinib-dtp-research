# Watermelon feasibility audit — 2026-11-28

Exploratory metadata-only development, not an independent validation study. Preserve previous bulk research. Real user-uploaded GSE150949 metadata SHA256 91da44b34714a1bcbb7f37b92aa371d55e53b09df42be7c89191223ebab6b1f4. No raw data committed.

56,419 longitudinal PC9 cells; 35,792 detected lineage barcodes; 10,268 distinct lineages; 1,463 lineages observed at day 14 in both replicates. The separate pooled experiment matrix has 23,168 unique genes and 50,735 columns exactly matching its metadata order; no malformed row lengths. Pooled metadata lacks lineage barcodes and cannot be joined to longitudinal PC9 data to train fate prediction. Longitudinal count matrix not supplied.

Observed gate majority: day-14 low = cycling, high = non-cycling, medium included in denominator. Strict majority margin 2*n_class - n_total > d guarantees unchanged observed-count majority after at most d arbitrary cell deletions. No guarantee on unobserved population fate, additions, or sorting/capture bias. Raw counts are stratified by FACS gate; obtain gate-specific sampling proportions before interpreting population proportions.

| d | accepted in both | agreement | cycling in rep1 / rep2 |
|---|---:|---:|---:|
|0|839|806|66 / 77|
|1|257|256|25 / 26|
|2|143|143|14 / 14|
|3|87|87|11 / 11|

**Negative control:** a simple minimum of two captured endpoint cells in each replicate (without deletion certification) already achieves 306/308 agreement; minimum three achieves 188/189. Thus apparent agreement gain is confounded by selecting larger lineages. Do not claim algorithmic superiority.

Early-count-only logistic regression baseline, same day, replicate transfer with 5 deterministic hash folds holding out barcode identities across replicates. No gene expression used.

| day | d | train->test | n | cycling | ROC-AUC | BA |
|---|---|---|---:|---:|---:|---:|
|3|0|1->2|817|100|.5054|.5095|
|3|0|2->1|797|58|.5119|.5113|
|3|1|1->2|362|33|.5767|.5448|
|3|1|2->1|369|21|.5852|.5439|
|7|0|1->2|504|38|.5434|.5575|
|7|0|2->1|584|35|.5566|.5624|
|7|1|1->2|256|14|.6555|.6284|
|7|1|2->1|296|14|.6706|.6358|

Different d values change test populations and are not equal-coverage model comparisons. Replicates share founding population; absence of detected progeny does not establish death. No prospective test or duration-independent DTP-vs-acute label claim.

Novelty gate: Oren et al. (2021) https://doi.org/10.1038/s41586-021-03796-6 already studied lineage fate and early gene programs; scStateDynamics (2024) https://doi.org/10.1186/s13059-024-03436-y analyzed the same temporal study; CloneOT preprint (12 Oct 2026) https://arxiv.org/abs/2610.16093 explicitly predicts clone-specific fate using Watermelon. Early fate prediction alone is not novel. Candidate question is sampling-aware, partially identified lineage labels with robust learning and equal-coverage controls; novelty unconfirmed. Require matching PC9 longitudinal expression, independent lineage-traced data, literature audit, and comparisons with size-only and CloneOT before claiming contribution.

Run: python lineage_audit.py GSE150949_metaData_with_lineage.txt.gz NEW_AUDIT.json
