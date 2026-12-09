# Historical output dependency inventory

Static inspection at 7022d04cd268c02c82a1998efbdc861ae5652712; not a full execution trace. Keep the original paths and immutable guards. The unified certification replay does not recover these earlier manuscript results.

| Stage | Direct historical prerequisites observed in code (selected) |
|---|---|
| 27 | scripts 21, 16, 07; data/metadata/evaluation_protocol.json; outputs/acute_challenge/16_washout_predictions.csv, 16_acute_vs_dtp_predictions.csv, 16_acute_vs_dtp_summary.json |
| 28 | stages 27 and 21; 27_summary.json, 27_predictions.csv, 27_selected_genes.csv; stage 16 summary |
| 34 | stages 21, 27, 28; 27_selected_genes.csv, 28_predictions.csv, 28_selected_genes.csv, 28_report.md |
| 35 | 34_predictions.csv, 34_summary.json; stage 27/28 frozen panel and predictions |
| 38 | stages 21, 27, 28, 34, 35; 35_predictions.csv and 35_summary.json |
| 39 | 35_predictions.csv; outputs/cross_study_contrast/31_summary.json, 31_predictions.csv; previous code hashes |
| 48 | stages 21 and 27; 38_predictions.csv; stage47_control_anchored/47_source_scores.csv, 47_source_oof_provenance.json |
| 49 | 48_predictions.csv, 48_provenance.json; 47_source_scores.csv, 47_source_oof_provenance.json; 38_predictions.csv |

The three legacy default-branch trees contained no exact matching filenames for the expected final-stage outputs inspected. Similar older analyses cannot replace them. No private contents copied. Additional transitive input and historical hash checks remain required before rebuilding. Prefer recovery of original files over running exploratory experiments again. If regeneration is necessary, use the original guarded stage order in a disposable checkout, retain original evidence separately, and record input/code/output hashes. Do not bypass mismatching hashes with edited constants. Do not archive the legacy repositories until retention review is complete.

The canonical repository already has the successful fresh-checkout certification snapshot; see results/replay/fresh-2026-12-09/provenance.json. It covers the unified certification experiments, not the historical staged pipeline above.

## Transitive historical prerequisites (follow-up inspection)

- Stages 01–05 produce GEO metadata, expression manifests and alignment, cleaning report, cohort review, prepared source matrix, and evaluation protocol. These paths are excluded from tracking by the historical ignore rules.
- Stage 16 requires stage 15 predictions/summary for its general challenge mode, and the frozen protocol, GEO sample metadata, expression alignment, raw manifest and source matrix for Acute/DTP, washout and three-class modes. Its explicit modes must be distinguished: do not assume every mode requires stage 15.
- Stage 21 requires stage 16 three-class predictions. Stage 31 additionally requires stage 17 PC9-excluded summary/predictions and the frozen 27/28 panels. Stage47 source OOF builder requires stage 38 predictions and original source scripts, and verifies reconstruction within its stated tolerance.
- Recovery of the original local metadata and output directories is preferred to reconstructing the exploratory pipeline. A newly downloaded GEO metadata snapshot or newly built protocol is not automatically equivalent to the historical one. Do not weaken hash guards.
- A follow-up name-based search in accessible Google Drive metadata returned no matching files; this does not prove originals do not exist locally or under other names.
- The four current diagnostic plots were successfully rendered from verified replay artifacts (run 48309945987, commit fd2516dae86b38fe815d8dcea6cd87438efbc4cd). They are not final manuscript figures. The preservation workflow verifies output digests and records a separate public Git-history path inventory.
