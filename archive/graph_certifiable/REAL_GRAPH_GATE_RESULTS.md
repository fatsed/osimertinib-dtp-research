# Real GSE193258 graph-structure gate — STOP

Actual execution on the user-supplied public GEO supplement GSE193258_RNAseq_log2TPM_abundance.tsv.gz. SHA256 c4bd1b3d7e158783347a7b678df70bec2c590728a59486d67fcb3a8e21750949. 19,712 unique genes, 60 columns of finite measurements. Main 36 columns selected by exact title and mapped to GSM IDs from https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE193258 . No historical manifest replay or independent download hash comparison. Source-only retrospective development, not independent validation. Acute 24h, DTP 21d. No new biological specificity claim.

Reproduce from this directory: python run_uploaded_gate.py PATH_TO_GEO_TSV_GZ NEW_OUTPUT.json
The runner calls the unchanged benchmark from real_graph_gate.py. 24 fits, 2592 mask predictions. No parameter changes after seeing real results. Raw data and full predictions are not committed.

## Mean of four fold metrics (rounded)

| Graph | Training | BA | Coverage | Selective error | Correct coverage | Box exact | Mixed vertices |
|---|---|---:|---:|---:|---:|---:|---:|
|mean|ERM|.6667|.3681|.2324|.2662|.9375|.50|
|mean|Box|.5417|.3773|.3277|.2546|.9074|.50|
|mean|DP|.6250|.3449|.3413|.2361|.4954|3.25|
|stable|ERM|.6458|.4722|.2681|.3472|.9398|.25|
|stable|Box|.6250|.5833|.3100|.3426|1.0000|0.00|
|stable|DP|.6250|.5856|.2267|.4282|.5903|2.00|

Stable DP clean DTP recall 3/12, no false positives. Stable Box DTP recall 6/12, six false positives. Stable DP masked DTP calls: 12 correct positive, 68 wrong negative, 64 abstained (144 correlated mask checks). Only HCC2935 had correctly accepted DTP calls. Raw Stable DP AUC mean .8819 is numerically misleading: H1975 and HCC827 scores essentially constant -1, varying at ~1e-13. Rounding scores to 8 decimals yields per-fold AUC .5, 1, .5, 1 respectively, mean .75. This rounding is a post-hoc diagnostic, not a new classifier or change to the gate.

## Per-fold correct coverage

| Line | Stable DP | Stable Box | Mean DP |
|---|---:|---:|---:|
|H1975|72/108|36/108|2/108|
|HCC2935|37/108|36/108|19/108|
|HCC827|46/108|46/108|46/108|
|PC9|30/108|30/108|35/108|

## Precommitted decision (REAL_GRAPH_GATE_PROTOCOL.md)

(i) mean correct coverage gain >= .05 vs both: PASS (+.08565 vs stable Box, +.19213 vs mean DP).
(ii) full-data BA no more than .05 lower: PASS (equal .625).
(iii) nonzero DTP acceptance per line: literal PASS (acceptance includes wrong calls), but clinically irrelevant: no correctly accepted DTP in three lines.
(iv) mean selective error no higher: PASS.
(v) strictly positive correct coverage differences vs both in >=3 of 4 folds: FAIL (2/4 vs each).
Overall STOP this particular heuristic. In H1975 the gain is from changing an effectively constant positive classifier to an effectively constant negative classifier, not restored discrimination. No evidence of a useful novel Osimertinib classifier. Do not tune this model on the same folds; keep all negative results and consider a fundamentally distinct research question with independent data. Main and manuscript unchanged.
