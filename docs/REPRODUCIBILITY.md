# Release verification and reproducibility

This is a release-preparation checklist, not a claim of a completed fresh-clone reproduction. Historical outputs remain unchanged.

## Evidence baseline

- Original development snapshot: `2648863b6f393c0be7b9c3b91b100a9c3d0d5681`.
- The contribution-audit directory, including the Khan implementation and recorded results, is part of that snapshot.
- Keep generated files separate from archived JSON; scripts using exclusive output creation require a new output filename.

## Source and input provenance

| Input | Location / record |
|---|---|
| GSE193258 RNA-seq | [GEO](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE193258); source log2TPM abundance supplement; expected SHA-256 in [rank completion README](../research/rank_completion/README.md) |
| Source sample/matrix manifests | [matrix_manifest.csv](../research/base_study/matrix_manifest.csv), [geo_title_manifest.csv](../research/base_study/geo_title_manifest.csv) |
| GSE255958 | [GEO](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE255958); use input format and hashes from [alias audit](../research/rank_completion/EXTERNAL_ALIAS_AUDIT.md) and [summary](../research/rank_completion/external_alias_summary.json) |
| Khan | [ISLP dataset](https://intro-stat-learning.github.io/ISLP/datasets/Khan.html); four exact CSV blob identifiers in [Khan protocol](../research/contribution_audit/KHAN_BENCHMARK.md) |
| GSE193256 / GSE150949 | Auxiliary ATAC and cross-platform analyses; consult their archived manifests and reports |

Raw data are not distributed here. Record the exact filenames, checksums, environment and commit before any fresh run.

## Unified replay entry point

Install the archived dependencies and package, then run each mode into a new output directory. Input filenames and expected hashes are recorded in [data/input_manifest.json](../data/input_manifest.json).

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
python tools/reproduce.py core --out local_runs/core
python tools/reproduce.py source --source /path/source.tsv.gz --out local_runs/source
python tools/reproduce.py target --source /path/source.tsv.gz --target /path/target.tar --out local_runs/target
python tools/reproduce.py khan --khan-dir /path/Khan --out local_runs/khan
```

The replay tool checks archived quantities (not historical wall-clock timings), logs each command and fails on mismatches. See [latest replay evidence](REPLAY_2026-12-09.md). Source/target CLI and the full fresh environment remain unverified.

## Reproduction commands to verify

Run from the repository root with the pinned Python environment. The angle-bracket placeholders must be replaced by actual paths. These commands were derived from the archived CLI definitions; they have not been executed as part of release preparation.

```bash
python research/rank_completion/test_audit.py
python research/shared_shift/test_unequal.py
python research/shared_shift/test_cutoff_status.py
python -m pip install -e .
python -m unittest discover -s tests -p test_rankcert_core.py -v
python research/shared_shift/run_gate.py <source_rna> research/base_study/matrix_manifest.csv <new_shared_json>
python research/contribution_audit/verify.py <source_rna> research/base_study/matrix_manifest.csv <new_shared_json> <new_solver_json>
python research/base_study/representation_control.py <source_rna> research/base_study/matrix_manifest.csv
python research/rank_completion/alias_transfer_audit.py <source_rna> <target_rna> <new_alias_json>
node research/contribution_audit/khan_benchmark.mjs <xtrain_csv> <xtest_csv> <ytrain_csv> <ytest_csv> <new_khan_json>
```

The Khan function was previously executed directly on retrieved data; the standalone Node CLI still needs a fresh-run check. Use the original input order and blob identifiers. Record Node version.

## Evidence map and guardrails

| Claim or computation | Source code | Archived evidence |
|---|---|---|
| Rank extrema | rank_completion/fast_rank_certificate.py; rank_completion/rank_certificate.py | contribution_audit/summary.json |
| Classical comparison and gap bound | contribution_audit/classical_and_gap.py; contribution_audit/verify.py | contribution_audit/CONTRIBUTION_AUDIT.md |
| Shared cutoff and BA sweep | shared_shift/shared_shift.py; shared_shift/run_gate.py | shared_shift/summary.json and contribution_audit/summary.json |
| External alias audit | rank_completion/alias_transfer_audit.py | rank_completion/external_alias_summary.json |
| Khan benchmark | contribution_audit/khan_benchmark.mjs | contribution_audit/khan_benchmark_results.json |
| Additional validation | archived audit records | contribution_audit/validation_summary.json |

Paths in this table are relative to `research/`. The earlier rank-completion README reports historical mask-order results; use the contribution-audit snapshot for the later solver comparison, not the older counts.

**Important API caveat:** `shared_shift.cutoff_interval` calculates the outer interval intersection, not an unconditional exact feasible set. The release-facing `checked_cutoff_interval(ref, source, gap_bounds)` reports `exact`, `outer_only`, or `infeasible` using the sufficient condition. Supply valid adjacent-exchange gap bounds for every reference. Before reporting sharp bounds, require exactness (or establish it separately), verify feasibility, and retain the independent-completion assumptions. The source shared-shift and external alias runners now explicitly check this condition; data-dependent replay after integration remains pending. Historical shared-shift runner output must be interpreted alongside the later contribution audit. Floating-point tolerance is not formally verified arithmetic.

## Release gates

- [ ] Install dependencies in a fresh environment and record Python/Node versions.
- [ ] Run algorithmic tests and record results.
- [ ] Retrieve and verify input data and provenance.
- [ ] Reproduce source models, exact solver comparison, shared-cutoff results, target alias audit and Khan benchmark.
- [ ] Check exactness status and distinguish outer bounds from sharp bounds in public entry points.
- [ ] Map final manuscript tables/figures to committed scripts and machine-readable artifacts.
- [ ] Review dependencies, licensing and publication permissions before tagging a release.
- [ ] Approve the release and update the default branch only after scientific review.

No historical experiment is deleted or silently relabeled. Do not claim independent biological validation or improved predictive accuracy from a deterministic certificate.

## Release core regression (2026-12-09)

Six tests passed locally (NumPy 2.3.5, SciPy 1.17.0), including 500 solver comparisons, 80 small exhaustive rank problems and 200 shared-BA enumerations. The six numerical-package files and regression test were verified by matching their Git blob hashes to commit `4f82483d42f37cff3103eb1fdb1c02f02b332677`. This does not certify later model relocation or data-dependent runner replay.
