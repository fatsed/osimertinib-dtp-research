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

## Extended script checks

At f41f2af547b3e22eb7564eb30122169414f4d480, SHA-256 of the following 19 scripts matched the fingerprints in the historical JSON records. Combined with the eight earlier checks, 27 distinct named script fingerprints have been matched. This is not an assertion that all historical code paths or full environments have been reproduced.

| File (under scripts/) | Matched SHA-256 |
|---|---|
| 01_geo_audit.py | 51a1363fd0c7e45a2596a7762b32bc52e06b479dddaa46ce54da307845cbf3e5 |
| 02_dataset_qc.py | e89df1303c081686a6bb2a6401f1334aa7358282b443ff0c56bf1bff868441c3 |
| 03_cohort_review.py | 5ee338dbe706dc9993488fac6796172e3d2cf9ffe627187739b0c30275d449cf |
| 04_prepare_dataset.py | b1c9ca25528535e86c5a8de107d5a4940e8a9f800ad16eeb36697afd698a2387 |
| 05_evaluation_protocol.py | c3207e84a53b5e0ae1b84afaf82f6fd86e0fee635680dfb8e95a4e2c351c7c97 |
| 06_baseline_models.py | 027d2138e4055e5777213a6e93ec3862eacc9a126f7e92c81614985177d6435e |
| 07_external_stress_test.py | d51e97ec3cece2e68d9449e3832d26f5cc6e5d4f35ff48dc9caa8a4e1a1ccbc6 |
| 08_robustness_controls.py | 3962789b061fe60472c3ac2e39631334fdb2e1778cd15b7d16753752e1bfe574 |
| 09_feature_rank_ablation.py | 4b27d3c034bd4648077f1dc1cba7a30ccae906ff22a155daf48bdaba1fb97b16 |
| 10_rank_domain_audit.py | 3979ecb670284f8a35cd23a0305ed3ae830e3822559ef3634106067cd94645ad |
| 11_source_only_gene_space_benchmark.py | c04672daf74145fcb084dae7bdd804b09d83af66f9b0c2269188f1d23a61351d |
| 12_consolidate_results.py | 78c10556f215aeeb51e17e7a460d626d0d701737910c93b1b3c2d430001bbcf8 |
| 13_cross_study_anchor_benchmark.py | 5bec08bdf6abe23205742233961fed78069d562b779de2237da9b8f29e9335f7 |
| 14_gse285632_locked_audit.py | 0de22de41533d492710d704e897fffd57c5f23f03882f6dff1c6d1f9897d3a8d |
| 15_rank_method_benchmark.py | 737eec747b1153a9048be5a7f19889a7d5f4141a2a41a4d17b0064179626ca19 |
| 16_acute_specificity_challenge.py | ffdb66c5ddb67607e393c05a3c91b3e46707a46bc302e00cebd4faf70d5ab67d |
| 17_three_class_external_transfer.py | 175a74cc92f1eb5bf1593c99e97172312ea4ca62157f3af7ee427a1ee5ec8b7d |
| 18_protocol_integrity_audit.py | 99e43009c86e76f10d76748c58054eb63cd838d9b67d6998248ad9ddba6aed83 |
| stage47_build_source_oof.py | 6a0bd8d4cb454e2bb0e60ba09f47009d09f9063318489e0d6406ecff28db7ac4 |

The recovered historical raw source and target digests also equal the public input manifest digests; the fresh workflows verified the actual public inputs. This does not verify every private raw copy or the historical processed-matrix fingerprint. Run IDs 48308904385, 48308904580 and 48309945987 were rechecked via job status: core, Khan, source, target and rendering all succeeded. No experiments were rerun by this follow-up. Original archive private retention is partial, and original ZIP bytes remain to be durably stored. See [release rights review](RELEASE_RIGHTS_REVIEW.md).
