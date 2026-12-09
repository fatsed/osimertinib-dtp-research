# Manuscript evidence map

Mapping for the current draft's numbering. This is a provenance inventory, not a claim that every table or figure has been regenerated.

| Draft item | Source code / expected output | Release status |
|---|---|---|
| Tables 1–4; Figure 1 | Literature, input manifest, model recipes, mathematical notation and workflow | Scientific and editorial review separate from replay |
| Table 5; Figure 2 | scripts/27_dtp_specific_contrast_benchmark.py and scripts/28_dual_contrast_ablation.py; outputs/dtp_specificity/27_predictions.csv, 27_selected_genes.csv, 27_summary.json, 28_predictions.csv, 28_summary.json | Scripts retained; original outputs not tracked |
| Table 6; Figure 3 | scripts/34_source_only_class_conditional_shrinkage.py, 35_contrast_protected_domain_shrinkage.py, 38_matched_source_dg_benchmark.py; outputs/domain_invariance/34–38 summaries/predictions | Original matched comparison outputs not tracked; protected baseline also supported by base-study archive |
| Table 7; Figure 4 | scripts/39_frozen_protected_external_transfer.py; outputs/cross_study_contrast/39_summary.json and 39_predictions.csv | Original four-variant external comparison missing from tracked results |
| Table 8; Figure 5 | scripts/48_control_relative_rank_model.py and 49_final_threshold_transfer.py; outputs/stage48_control_relative_rank/ and outputs/stage49_final_check/ | Original 32-prediction reference-assisted results not tracked; distinct from two-reference shared-shift experiment |
| Table 9 | research/base_study/washout_gate.py, representation_control.py; washout_results_summary.json | Archived BA, AUC and DTP counts agree with draft; full prediction/F1 replay pending |
| Table 10; Figure 6 | research/contribution_audit/verify.py; contribution_audit/summary.json | Four mask-count rows match; full per-mask widths and timing replay pending. Historical rank-completion README uses different mask order |
| Figure 7 | research/shared_shift/run_gate.py; shared_shift/summary.json | Archived group metrics available, fresh replay pending |
| Table 11; Figure 8 | research/rank_completion/alias_transfer_audit.py; external_alias_summary.json | Archived coverage, scores and metrics available; fresh replay pending |
| Table 12; Figure 9 | research/contribution_audit/khan_benchmark.mjs; khan_benchmark_results.json | Entire benchmark function output reproduced exactly; Node CLI and figure rendering pending |

The existing scripts/study_figure_gallery.py generates historical candidate artwork from Stages 21/27/38/39/48/49. It requires the original immutable local outputs and is not the full final-figure generator. Do not claim that it regenerates Figures 6–9. Recover missing outputs or regenerate through their original, checksum-guarded stages before replacing draft tables or figures. Never manufacture prediction-level scores from a rounded table.

Table 5–8 scripts remain under scripts/ rather than being relocated: inter-stage imports, fixed path checks and expected historical hashes make bulk relocation risky, and they are still manuscript evidence. Stopped graph and robust-margin directions are already separated under archive/. No results were overwritten and no manuscript text was changed by this inventory.
