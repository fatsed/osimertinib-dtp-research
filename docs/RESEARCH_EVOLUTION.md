# Research evolution and retention policy

The single active codebase for the current manuscript is `fatsed/osimertinib-dtp-research`, branch `main`. Consolidation means a navigable, reproducible research record, not erasure of exploratory work or indiscriminate merging of Git histories.

## Scientific development map

The following is a conceptual progression of the scientific questions, not a claim about the chronological ordering of repository creation. Earlier tasks have different class definitions and evaluation cohorts.

| Research phase | Purpose | Evidence and location | Interpretation |
|---|---|---|---|
| Data feasibility and cross-study confounding | Investigate labels, dataset eligibility, cell-line and measurement differences | Historical feasibility work retained in original repositories; canonical `scripts/` and input manifest | Exploratory; distinct DTP/resistance and other endpoints are not interchangeable |
| Predictive development and generalization | Source-only baselines, feature selection, group-aware comparisons, score diagnostics | [Archived public exploratory snapshot](../archive/legacy_response_ml/README.md); additional legacy evidence retained at original access levels | Retrospective, no independently validated model superiority |
| Matched osimertinib case study | DTP-versus-rest, dual-contrast, protected shrinkage, frozen transfer, reference-assisted threshold tests | [Historical staged scripts](../scripts/); [recovery record](HISTORICAL_EVIDENCE_RECOVERY.md); [manuscript evidence map](MANUSCRIPT_EVIDENCE.md), Tables 5–8 | Negative transfer results and stopped directions retained |
| Methodological development | Exact rank-completion, shared-threshold bounds, numerical verification and independent Khan benchmark | [Research snapshot](https://github.com/fatsed/osimertinib-dtp-research/tree/2648863b6f393c0be7b9c3b91b100a9c3d0d5681); [research modules](../research/); [numerical package](../src/rankcert/) | Conditional decision invariance, not label correctness or established global novelty |
| Release preparation | Fresh checkout verification, preservation of derived results, reproducible diagnostics | [Verified replay provenance](../results/replay/fresh-2026-12-09/provenance.json); [figure manifest](../results/replay/fresh-2026-12-09/figures/manifest.json) | Verified unified replay, not full historical manuscript reproduction |

## One entry point, retained history

- All active manuscript changes go to canonical main (or temporary review branches there). No additional repository is needed.
- Retain all original legacy repositories, branches, tags and commit history. Where archival is appropriate after dependency and retention review, use GitHub read-only archival rather than deletion. Do not rewrite history, force-push, or merge unrelated repository histories merely for appearance.
- Public historical work is linked by immutable commit where possible. Private legacy code, private data, unpublished manuscript files and private repository metadata are not copied to this public repository. Keep authorized retention and evidence access separate. Do not make a private repository public to simplify navigation.
- Bring in only demonstrably relevant and redistribution-cleared code or artifacts, under a distinct historical namespace with original source repository/path/commit or archive digest, access classification, scientific endpoint, and verification status. Preserve the original bytes or explicitly label transformed copies. Do not overwrite canonical algorithms or frozen outputs. Existing fixed-path historical scripts remain in place until dependencies are verified.
- If a historical result contributes to the current manuscript, link it explicitly in the evidence map. Otherwise retain it as exploratory history or a negative result, not additional evidence for the final method.
- The recovered local archive is not yet durably stored in an approved repository; recording its digest and verified counts is not equivalent to preserving the original bytes. The two earlier replay JSONs remain unrecovered; the new replay snapshot is separate.
- The independent sensitivity-tail learning project remains outside this manuscript.

No legacy repository is archived or deleted by this documentation change. The full historical dependency audit, private evidence retention, licensing and release review remain open. Stage 1 is not closed.

## Selective evidence retention — 2026-12-09

See [archived original public response-ML code and reports](../archive/legacy_response_ml/README.md), [source blob manifest](../archive/legacy_response_ml/manifest.json), and [Stage 1 follow-up audit](STAGE1_FOLLOWUP_2026-12-09.md). This complete tracked snapshot (144 files) is historical evidence, not a second active pipeline. Original Git history and untracked inputs remain separate. Additional legacy evidence is retained at its original private access level; no private material was moved here.
