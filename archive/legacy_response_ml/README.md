# Selected public response-ML development evidence

Original public files from [osimertinib-response-ml at 3130b2051639ada5bbed82596a42c4e592966eac](https://github.com/fatsed/osimertinib-response-ml/tree/3130b2051639ada5bbed82596a42c4e592966eac). The upstream repository and all Git history are retained. No private repository material, raw data, or manuscript is imported. Exact original Git blob identities are recorded in manifest.json.

## Scientific role

- Stage 34: source-only 19,712-gene correction versus earlier 18,013-gene intersection; sensitivity analysis, not new validation.
- Stage 35: fixed binary Acute-versus-DTP benchmark (24 observations); different endpoint from the final 36-observation DTP-versus-rest task.
- Score and threshold diagnostics: ranking versus fixed decisions. Recorded fixed-zero and training-side threshold BA were 0.8333 and 0.7917; transductive median alignment reached 1.0 on balanced, previously inspected folds and is not inductive validation.
- Cross-study stress test: previously inspected six Acute/DTP target observations and target-intersected gene space; distinct from the final nine-sample PC9 transfer.

These are original archived reports and selected scripts, not fresh runs, replacements for Tables 5–8, or active rankcert code. The copied scripts retain historical paths/imports; transitive dependencies, protocol reports and input matrices are not all included. For original execution use the full pinned upstream checkout and its original dependency/input checks. Do not add this namespace to the installable package or silently mix endpoints.

No explicit project license was identified at the inspected tip. Author-directed preservation of already-public material is not a general third-party redistribution grant; publication license and dependency/input rights review remain open.

## Stage-35 dependency retention

The original binary benchmark modules for cohort/split validation, feature selection, baseline models and metrics, package initializers, and packaging metadata are preserved under this archive. They are not part of the canonical rankcert package. Other historical model modules, the Stage-32 runner, protocol reports and input matrices remain dependencies of the upstream checkout; this is not a standalone replay. No experiment was rerun.
