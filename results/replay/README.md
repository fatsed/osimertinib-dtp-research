# Uploaded-data replay evidence index — 2026-12-09

This index records selected results from the prior uploaded-data reconstructed replay. It is not the output of the standalone fresh-clone runner. The two JSON artifacts exist in the research conversation; the full artifacts and exact reconstruction runner are not yet tracked in this repository. This index is a transcription of their inspected summaries, not a replacement for them.

| Artifact | SHA-256 |
|---|---|
| rankcert_uploaded_replay.json | f6671e73009e5b301147279e656981e9f8e261f63cd9c03e4ab8447d303f6000 |
| rankcert_mask_replay.json | 391c9d7f44087934d84eebffdcf323d78627f9d59eb8a73dcc06b65e3ccc3d0e |

Both uploaded GEO inputs were checked against data/input_manifest.json and matched exactly. The source replay artifact records NumPy 2.3.5 and pandas 2.2.3.

Table 9 pooled BA (36 retrospective LOCO profiles): OLS raw 0.6875, OLS rank 0.7708333333333333, dual raw 0.9166666666666666, dual rank 0.8958333333333334, protected rank 0.9375.

Table 11: raw vs reconciled target panel 93/100 vs 100/100; BA 0.5 and AUC 1.0 in both; zero of three DTP detections in both; certified 0/9 vs 9/9, including three incorrect after reconciliation.

Table 10: exact vs box accepted counts for 7, 10, 20, 30 masks: 225/161, 151/89, 13/0, 0/0 (720 evaluations per mask count). Maximum solver difference 3.552713678800501e-15.

Shared-threshold summary: all 604 recorded cases exact under the sufficient condition. At 7 and 10 missing genes, mean lower shared BA bounds 0.214375 and 0.062291666666666655 vs independent 0.01875 and 0.003125. These are conditional bounds, not accuracy or independent biological replication.

Open: commit full replay artifacts and reconstruction provenance; run the standalone source/target/Khan modes in a fresh environment; recover missing historical evidence. No independent DTP validation or novelty claim follows from this replay.

## Subsequent fresh-checkout replay

All four standalone modes subsequently passed on commit 7022d04cd268c02c82a1998efbdc861ae5652712. See [fresh-2026-12-09/provenance.json](fresh-2026-12-09/provenance.json) for exact output hashes, [core/Khan run](https://github.com/fatsed/osimertinib-dtp-research/actions/runs/48308904385) and [source/target run](https://github.com/fatsed/osimertinib-dtp-research/actions/runs/48308904580). The full JSON and log outputs from those runs are versioned here. These are newly executed standalone outputs, not the earlier rankcert_uploaded_replay.json or rankcert_mask_replay.json. The old artifacts remain unrecovered.
