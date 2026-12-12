# Reviewer quick start — review candidate, 2026-12-11

This is an entry point for the existing computational evidence, not a release, a new experiment, or a claim that the current unpublished manuscript has been checked. The numerical integration baseline is `0c9ecdb6a577e851d0f3231e5e7514048cc9bae1`. The editorial figure exports are preserved at `4975d9c7563f1ede779a9f564235057cadbcecf7`. All three standard fresh-checkout jobs and the editorial integrity audit passed on `17548a23e16e0c1caf82b98ef046ee481ecc6936`: [standard CI](https://github.com/fatsed/osimertinib-dtp-research/actions/runs/48861430563), [integrity CI](https://github.com/fatsed/osimertinib-dtp-research/actions/runs/48861430687). The separate [reviewer-readiness workflow](https://github.com/fatsed/osimertinib-dtp-research/actions/runs/48863201748) completed successfully on `0d8fb0439132e752c233076878f51c7489954e6c`: the declared minimum-version wheel check and both dependency-inventory jobs passed. This is scoped Linux evidence, not a general compatibility or license clearance.

## 1. Get the review candidate

```bash
git clone --branch review/figure-typography-pilot-2026-12-11 https://github.com/fatsed/osimertinib-dtp-research.git
cd osimertinib-dtp-research
git rev-parse HEAD
```

Record the SHA and optionally detach at the reviewed commit for subsequent reruns. Do not use main as a substitute. The public package is called rankcert-transcriptomics, import rankcert. The name remains provisional. No project license has yet been granted; see the rights review.

## 2. Choose the appropriate execution path

| Goal | Environment | Entry point |
|---|---|---|
| Install numerical package and run small exact examples | Python 3.13.5, NumPy 2.3.5 (verified wheel environment) | `pip install .`; rational API below |
| Run all data-independent regression checks | Python 3.13.5, requirements-replay.txt | `python tools/reproduce.py core --out local_runs/core` |
| Replay Khan | Same plus Node.js 22.16.0, four checksum-locked public CSVs | `python tools/reproduce.py khan --khan-dir /path/to/Khan --out local_runs/khan` |
| Replay Osimertinib source/target | Same plus original processed GEO files | [Reproducibility](REPRODUCIBILITY.md) |
| Inspect and regenerate manuscript artwork | Separate Python 3.13.5 figure environment, Liberation Sans | [Editorial suite](EDITORIAL_SUITE_INTEGRITY_2026-12-11.md) |
| Independently recount MILE / compare processed replay | Authorized original archive and frozen inputs, not the public package alone | [Offline replay](OFFLINE_EVIDENCE_REPLAY.md), [processed-input replay](FINAL_PROCESSED_INPUT_REPLAY.md) |

Use separate environments for the core, replay and figures. Do not install historical requirements.txt as the recommended replay environment. The historical version snapshot requirements-replay-lock-py313-linux.txt is not a complete wheel-hash or OS lock. The declared floor Python 3.10 / NumPy 1.24.0 passed the separate isolated Linux wheel check in the reviewer-readiness run above; do not infer all Python/NumPy/platform combinations are certified.

### Minimal exact example (synthetic; no biological data)

In a fresh Python 3.13.5 environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.3.5
python -m pip install --no-deps .
python -m pip check
python - <<'PY'
from fractions import Fraction as F
from rankcert.rational import rank_bounds, half_gap_bound, certify_cohort
assert rank_bounds([2,-1], [0,None]) == (F(0), F(3,2))
assert half_gap_bound([2,-1], [0,None]) == F(3,4)
result = certify_cohort([2,-1], 0, [[0,1]], [0,0],
                        [[0,1],[1,0]], [0,1])
assert result['status'] == 'exact'
assert result['decisions'] == [-1,1]
assert result['ba_bounds'] == (F(1),F(1))
print(result)
PY
```

Use a separate fresh environment for full replay and run from repository root:

```bash
python -m pip install -r requirements-replay.txt
python -m pip install --no-deps -e .
python -m pip check
python tools/reproduce.py core --out local_runs/core
```

Choose a new output directory for each replay. The core mode invokes all unittest tests, rank audit, unequal-class audit, cutoff status and model algebra checks. For input acquisition and checksums consult the input manifest and reproducibility guide. The numerical API contract is documented in [PUBLIC_API.md](PUBLIC_API.md). Top-level imports retain historical float semantics; rational inputs preserve represented arithmetic and require correct ordered feature mapping. Do not interpret outer_only as a feasibility certificate.

## 3. Find the evidence without reading development history

| Item | Canonical location |
|---|---|
| Exact rational certificate | [src/rankcert/rational.py](../src/rankcert/rational.py) |
| Proof and assumptions | [Tie-aware proof review](../research/rank_completion/TIE_AWARE_PROOF_REVIEW_2026-12-10.md) |
| Public regression/oracles | [tests](../tests/) |
| Frozen scientific claims and limitations | [Scientific freeze candidate](SCIENTIFIC_FREEZE_CANDIDATE_2026-12-10.md) |
| Osimertinib / Khan replay outputs | [Verified replay](../results/replay/fresh-2026-12-09/) |
| Matched benchmark tables | [Benchmark CSVs](../results/publication_candidates/2026-12-11-benchmarks/) |
| MILE primary evaluation-only audit | [672-profile report](../research/independent_benchmarks/results/mile_evaluation_only_audit_2026-12-10.json) |
| Separate reference sensitivity | [640-profile report](../research/independent_benchmarks/results/mile_reference_sensitivity_2026-12-10.json) |
| Computational integrity / artwork | [Seven editorial figures](../results/publication_candidates/2026-12-11-editorial-suite/) |
| Novelty and prior work | [Follow-up](NOVELTY_FOLLOWUP_2026-12-11.md) |
| Historical manuscript evidence | [Evidence register](MANUSCRIPT_EVIDENCE_REGISTER_2026-12-11.md) |
| Processed-input replay evidence | [10-job successful historical report](final_processed_input_replay_2026-12-10.json) |

Earlier scripts and figure versions are retained rather than moved or deleted: some have inter-stage imports or fixed path checks. Research-only disconnected algorithms are not public API guarantees. Historical figure numbering is not current manuscript numbering.

## 4. Verify or regenerate figures

The standard-library verifier checks the frozen computational path set, source hashes, exported file hashes and key denominators:

```bash
python tools/verify_editorial_suite.py --report local_runs/editorial-verification.json
```

In a separate fresh Python 3.13.5 environment, install Liberation Sans on the host and:

```bash
python -m pip install matplotlib==3.10.8 numpy==2.3.5 Pillow==12.3.0
python tools/plot_editorial_suite.py --out local_runs/editorial-fresh
```

Use existing vector originals for manuscript placement. Fresh rendering may vary with font/build environment; verify scientific data and print placement, not a blanket promise of cross-machine byte identity.

## 5. Outstanding review gates

Issue #12: MILE patient/center linkage and probe sequence equivalence unverified. Issue #20: full-text/citation-chain and naming review not resolved. Issue #21: current manuscript claims/tables/captions, historical outputs, dependency and institutional rights. Prior processed-input replay and archived evidence do not establish raw preprocessing replay, full auxiliary manuscript reproduction, clinical validity, or population-level generalization. No license or public raw-data redistribution authorized. No main merge, tag or release.

The dependency metadata collector reports installed package versions, Requires-Python, License-Expression/License/classifiers and license-file declarations. It is an inventory, not legal clearance, an SBOM of every OS component, or a vulnerability scan. Missing or ambiguous license metadata needs manual review.
