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
