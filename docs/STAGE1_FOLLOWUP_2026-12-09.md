# Stage 1 follow-up — historical script lineage (2026-12-09)

Audited public main: 741895efb0ae270cf3142fd870b5d3245a5a8f83. Local reference reported by author: c397b1f620009861d4bea5879388448799ec6629. GitHub compare reports main 54 commits ahead, zero behind that reference. This is an online ancestry check, not a check of the author's current working tree.

## Historical script byte checks

SHA-256 was calculated over raw bytes retrieved in base64 from both pinned commits, using an implementation checked against the standard abc test vector. The eight expected digests below are recorded in recovered historical JSON. All eight matched at both refs; no script was edited.

| Stage | Script | SHA-256 (both refs) |
|---|---|---|
| 21 | 21_group_consistent_rank_selection.py | 5e0dd8447eabfe46c7c7db66ee8ff8c3a1769d40d1bb441e6687c13253a3d3bc |
| 27 | 27_dtp_specific_contrast_benchmark.py | a978ab9c07bd8294e6158dba56d2d7aed818a793fe32638f48585c5bd773f10f |
| 28 | 28_dual_contrast_ablation.py | f7d765ee39f06ba57195e0d6860d6271bd395f974adef208054e4692c26cd38c |
| 31 | 31_gse255958_frozen_contrast_transfer.py | 4c0ba38547f14aa843edfd1c51f63903eb213c993e0f359b9438a2c378e02460 |
| 34 | 34_source_only_class_conditional_shrinkage.py | ee9986bea4fb84b0c84c14de81bad5c63b53e65742c723acba7b14b589445c6a |
| 35 | 35_contrast_protected_domain_shrinkage.py | 52d330f9fc26ee15c3fb08751ca509653a2e42b567ba16dadd1009b16953642b |
| 38 | 38_matched_source_dg_benchmark.py | ab0edb983213b2772a4358597484ca031c79f9e37b22e81b6b7f81cce908c458 |
| 39 | 39_frozen_protected_external_transfer.py | 07c399ca562a6e56459c3651851e8f0429a51a24c14401b50d8a0090f9a876d2 |

## Recovered evidence

Archive checksum matches earlier recovery; CRC passed, 193 actual files and two directory markers. 94 digest occurrences match 55 recovered files; another 80 distinct digests do not match archive-member bytes (including code, raw data, derived matrices and in-memory fingerprints, not necessarily missing files). Basic screening identified two files with local paths; keep the original archive private. Current 26-page manuscript hash matches MANUSCRIPT_EVIDENCE.md. The two prior uploaded-data replay JSONs remain unrecovered. Private retention has started but is incomplete.

## Public integration and remaining gates

See [selected original public code and reports](../archive/legacy_response_ml/README.md) and [manifest](../archive/legacy_response_ml/manifest.json). No merge, no active algorithm changes, no private contents. Complete private archive retention, remaining historical code/input and derived-matrix hash verification, semantic dependency and explicit licensing review, local worktree inspection before fast-forward, and historical evidence reproducibility. Archive former repositories only after dependency/retention clearance. Stage 1 remains open; no Stage 2 or formal release approval.
