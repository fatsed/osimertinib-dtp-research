# Public response-ML historical snapshot

All 144 tracked files from `fatsed/osimertinib-response-ml` at commit `3130b2051639ada5bbed82596a42c4e592966eac` are retained here. See [original README](ORIGINAL_README.md) and [manifest](manifest.json). The upstream repository and all Git history are retained. No private repository material, raw data, or manuscript is imported. Exact original Git blob identities are recorded in manifest.json.

## Scientific role

- Stage 34: source-only 19,712-gene correction versus earlier 18,013-gene intersection; sensitivity analysis, not new validation.
- Stage 35: fixed binary Acute-versus-DTP benchmark (24 observations); different endpoint from the final 36-observation DTP-versus-rest task.
- Score and threshold diagnostics: ranking versus fixed decisions. Recorded fixed-zero and training-side threshold BA were 0.8333 and 0.7917; transductive median alignment reached 1.0 on balanced, previously inspected folds and is not inductive validation.
- Cross-study stress test: previously inspected six Acute/DTP target observations and target-intersected gene space; distinct from the final nine-sample PC9 transfer.

These are original archived reports and scripts, not fresh runs, replacements for Tables 5–8, or active rankcert code. The copied scripts retain historical paths/imports; all files tracked at the pinned commit are included, but original untracked inputs and the original execution environment are not supplied. Use the original dependency/input checks for any historical replay. Do not add this namespace to the installable package or silently mix endpoints.

No explicit project license was identified at the inspected tip. Author-directed preservation of already-public material is not a general third-party redistribution grant; publication license and dependency/input rights review remain open.

## Stage-35 dependency retention

The original binary benchmark modules for cohort/split validation, feature selection, baseline models and metrics, package initializers, and packaging metadata are preserved under this archive. They are not part of the canonical rankcert package. The remaining historical model modules, Stage-32 runner, Stage-31 protocol and baseline/Stage-32/34 reports, plus five selected tests, are now retained here. Original input matrices and other upstream dependencies remain outside this archive; this is not a standalone replay. No experiment was rerun.

The Stage-31 protocol and Stage-32/34 reports preserve original split membership, comparison history and source-only feature-universe sensitivity evidence. They are retrospective development records, not prospective registration or independent validation. The historical tests have been preserved byte-for-byte, not executed as part of this consolidation.

## GEO provenance and input preparation

Stage 32's locked-manifest verification requires the original Stage-30 GEO provenance report, alongside the historical source matrix and metadata. The report, Stage-29 scale audit, compatibility report, Stage-30/31 code and selected preparation scripts and tests are now retained byte-for-byte. These are public historical records and do not independently establish biological labels, cross-study measurement equivalence or validation. The historical input matrices, metadata and remaining dependencies are not all present; the archive is not a standalone replay. No results were regenerated.

## Exploratory failures and robustness evidence

Original scripts, reports and selected tests for PC9 failures, cell-line generalization, cross-study transfer, washout, cell-cycle sensitivity, feature stability, pairwise and reference-conditioned development are preserved here to document the research path, including negative results. Their cohorts, feature universes, endpoints and validation status are not interchangeable with the final study. No historical experiment or test was rerun. The upstream pinned checkout remains the reference for the original Git history; this is not a standalone replay.

## Complete tracked snapshot

The final retention pass includes the remaining scripts, reports, tests, documentation, 14 original PNG figures, and the original cohort-audit workbook. All 144 source paths have byte-identical Git blobs in the manifest; the original README is renamed to `ORIGINAL_README.md` to preserve the separate archival guide. No raw expression files or private repository content were added. The original repository remains the authority for its full commit history. A complete tracked snapshot does not supply untracked historical inputs, validate the contents of every artifact, or establish publication rights. No experiment or historical test was rerun.
