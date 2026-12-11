# Manuscript evidence register — 2026-12-11

Baseline integration commit: 775e8f90d258c6f792ee88f827911b25917c90cf. This register supplements MANUSCRIPT_EVIDENCE.md, not a replacement of historical evidence or approval of a manuscript. The last identified 26-page draft is the 2026-12-09 DOCX (SHA-256 recorded there). The current author-edited draft was not accessible in this session; the table numbers below are provisional historical references. No private file, raw data, manuscript text, or storage locator is published.

## Evidence-to-claim map

| Claim / item | Canonical source on this branch | Status and limitation |
|---|---|---|
| C1 tie-aware shared threshold and exact/outer/infeasible | research/rank_completion/TIE_AWARE_PROOF_REVIEW_2026-12-10.md; src/rankcert/rational.py; tests/test_joint_cohort_oracle.py | Conditional mathematical result; no global novelty claim. New ties and independent completions required. Gate failure not proof of disconnection. |
| C2 attained rank bounds, conditional BA | research/rank_completion/FINAL_CONTRIBUTION_AUDIT_2026-12-10.md; docs/PUBLIC_API.md; docs/DISCONNECTED_CERTIFICATE_REVIEW_2026-12-11.md | Classical optimization specialization; rational arithmetic for represented inputs. Disconnected research solvers not public API. |
| Tables 5–8, Figures 2–5 (older draft) | docs/HISTORICAL_EVIDENCE_RECOVERY.md; docs/HISTORICAL_OUTPUT_DEPENDENCIES.md | Historical count/BA reconciliation reported; original output bytes and full dependency chain not verified in this session. Retain only claims matched to actual original outputs; do not substitute newer replay. |
| Table 9 (older draft), washout/sham | results/replay/fresh-2026-12-09/source/washout.json | Replayed summary and prediction rows. Protected, washout-protected and sham-protected have equal reported pooled BA (0.9375). Do not claim extra benefit from washout/sham; all draft cells, F1, supplementary ATAC and robust-margin claims still need review. |
| Table 10, Figure 6 (older draft) | results/replay/fresh-2026-12-09/source/solvers.json; results/publication_candidates/2026-12-11-benchmarks/fixed_cutoff.csv | 720 repeated cases per missing count; Exact means attained score extrema with historical floating evaluation. Zero coverage at k=30 is a valid negative result. |
| Figure 7 (older draft) | results/replay/fresh-2026-12-09/source/shared.json; results/publication_candidates/2026-12-11-benchmarks/shared_cutoff.csv | 604 shared-cutoff cohorts; 4 clean and 200 each at k=7,10,20. 7 evaluation specimens per cohort after excluding references. All archived sets exact/feasible; BA width reaches 1 at k=20. |
| Table 11, Figure 8 (older draft) | results/replay/fresh-2026-12-09/target/external_alias.json | Retrospective target, 9 profiles, reconstructed source model. Raw exact accepts 0/9; alias-corrected accepts 9/9, including 3 wrong. Fixed-zero corrected BA 0.5; shared BA [0.5,1] conditional on 7 evaluation profiles. No independent transfer claim. |
| Table 12, Figure 9 (older draft), Khan | results/replay/fresh-2026-12-09/khan/khan.json; both benchmark CSVs | 63/20 original train/test, four one-vs-rest tasks. Repeated cases, not independent profiles. At k=7 exact 2212/2400, 16 wrong; box 2165/2400, 11 wrong. At k=30 exact 256/2400, box 31/2400; shared coverage 0/2160. |
| MILE controlled and pathway masks | research/independent_benchmarks/results/mile_evaluation_only_audit_2026-12-10.json; docs/archived_evidence_verification_2026-12-10.json | Primary evaluation-only denominators below. Historical archive retained privately, no patient/center or sequence-level independence established. |
| MILE platform missingness | research/independent_benchmarks/MILE_AFFINE_RESULTS.md | Source-full 45/100 observed; zero fixed and shared certification and BA [0,1] across all three models; selective error undefined, not zero. |
| MILE reference sensitivity | research/independent_benchmarks/results/mile_reference_sensitivity_2026-12-10.json | Separate common 640-profile holdout. 68,040 repeated configurations; no population inference. |
| Rational real-data numerical audit | research/contribution_audit/results/rational_real_data_2026-12-10.json; research/contribution_audit/results/rational_artifact_audit_2026-12-10.json | 17,934 score cases and 1,086 cohort cases; stored-endpoint oracle is not independent attainment proof. No observed comparator decision disagreement in audited cases; inward floating rounding observed. |
| Scalability and process memory | docs/SCALABILITY_RESULTS.md; docs/RSS_AUDIT_RESULTS.md; adjacent research/contribution_audit/results JSONs | 1,110 timing method-input rows and 222 isolated RSS rows, separate runs. Old RSS inconclusive; isolated RSS control passed. Protocol caps not measured failures. |
| Watermelon / auxiliary historical analyses | research/watermelon/DAY3_EXPRESSION_GATE.md; research/watermelon/day3_expression_gate.json; docs/MANUSCRIPT_EVIDENCE.md | Different task (cycling vs noncycling), exploratory. Do not treat as same-task independent DTP validation. ATAC, robust margin, historical stage 36 require item-level reconciliation. |
| Reproducibility | docs/final_processed_input_replay_2026-12-10.json; docs/archived_evidence_verification_2026-12-10.json | Processed inputs and fixed mapping/masks; not raw data preprocessing. Prior private archive verification recorded 20 original ZIP digests, not all workflow artifacts. |
| Publication figures | results/publication_candidates/2026-12-11/; results/publication_candidates/2026-12-11-benchmarks/ | Numerical files preserved; author rejected typography and appearance. No final numbering or visual approval. |

## Denominator lock for MILE

Do not mix these scopes:

| Scope | Repeated cases | Exact accepted | Box accepted | Exact wrong | Box wrong |
|---|---:|---:|---:|---:|---:|
| Historical fixed-zero archive (674 profiles, 1620 scenarios) | 1091880 | 572037 | 492164 | 5811 | 4559 |
| Evaluation-only (672 profiles, same 1620 scenarios) | 1088640 | 570332 | 490767 | 5811 | 4559 |

Difference: 3240 reference-case entries, exactly two per scenario. The primary evaluation-only comparison is 52.39% vs 45.08% coverage (+7.31 percentage points), selective error 1.02% vs 0.93% (wrong/accepted). No improvement-in-accuracy claim. Shared BA strictly tightens in 1161/1620 scenarios; mean width reduction 25.69 percentage points; shared invariant coverage 3.42%, median zero. Separately, reference sensitivity uses 640 profiles, 68,040 configurations and 43,545,600 repeated case-configuration evaluations. No count is a patient sample size.

## New transcription check

In this session a separate direct check of the GitHub CSV and JSON values verified all 16 fixed-cutoff rows, all 16 shared-cutoff rows, and seven MILE sensitivity aggregate rows plus denominator relations, without refitting or running a score solver. The new standard-library unittest repeats the comparisons and validates frozen export checksums:

    python -m unittest discover -s tests -p test_manuscript_evidence.py -v

The unittest will be run in standard core CI. This is a consistency test of archived evidence, not experimental replication or manuscript cell verification. No historical figure or table bytes changed.

## Remaining release gates

- Obtain current author-edited manuscript (DOCX/PDF or private document link), compare each actual table cell, claim and caption to this register. Tables 5–8 historical originals and full dependency checks remain incomplete; preserve privately until rights cleared, or explicitly remove unsupported items with author agreement.
- Keep #12 (MILE provenance), #20 (residual literature/naming), #21 (manuscript, retention and permissions) open.
- Revise figures with a new typography/layout version; never overwrite previous exports. No choice of target venue/font or final license made here.
- Review archive retention and rights; no private data or current draft committed. Final release and main merge require separate authorization.
