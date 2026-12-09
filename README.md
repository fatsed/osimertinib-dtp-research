# Exact Rank-Completion and Shared-Threshold Certification for Transcriptomic Classifiers: An Osimertinib Case Study

Research code for conditional robustness of fixed affine rank-based transcriptomic classifiers, with osimertinib-associated treatment states as a case study.

**Status:** release preparation / research review. This repository does not establish clinical utility, independent DTP validation, biological specificity, or priority over classical optimization algorithms. A certificate concerns decision invariance, not predictive correctness.

## Canonical working repository

`main` is the single active working branch for this manuscript. Start with [`src/rankcert/`](src/rankcert/) for the final algorithms, [`tools/reproduce.py`](tools/reproduce.py) for the verified experimental entry point, and [`tests/`](tests/) for regression checks. Earlier research and archived code are evidence, not alternative active implementations. The historical research and release branches are retained for provenance, not parallel development. See [repository consolidation](docs/REPOSITORY_CONSOLIDATION.md) and [publication roadmap](docs/PUBLICATION_ROADMAP.md). This is a working research snapshot, not a publication-ready release.

## Research journey

The final codebase is the entry point to the full scientific development record. Earlier feasibility studies, predictive experiments, failed transfer attempts and stopped directions are retained as historical evidence, not competing active versions. See [research evolution and retention policy](docs/RESEARCH_EVOLUTION.md) for the links, scientific roles and boundaries between earlier work and the final certification framework.

## Core methods

- Exact score extrema over admissible rank completions, preserving observed order and ties.
- Convex-hull solver, checked against dynamic programming and classical chain decomposition; pairwise box relaxation as a comparator.
- Reference-based shared-cutoff uncertainty: the interval is exact only under the stated sufficient condition (or separate proof of exactness).
- Conditional empirical balanced-accuracy bounds under independent specimen completions.

The scheduling equivalence and assumptions are documented in [the contribution audit](research/contribution_audit/CONTRIBUTION_AUDIT.md). The hull solver is a specialization, not a new general scheduling algorithm.

## Data and evaluation

| Dataset | Role |
|---|---|
| GSE193258 | 36 primary profiles, four cell lines; retrospective leave-one-cell-line-out DTP vs Control + Acute |
| GSE255958 | Nine previously inspected PC9 profiles; frozen cross-study stress test, not independent validation |
| Khan (ISLP) | 63 training and 20 test profiles; separate computational benchmark, not validation of the DTP classifier |
| GSE150949 | Exploratory pooled single-cell cross-platform stress test |

Earlier Control/DTP and three-class endpoints are distinct from the principal DTP-versus-rest task. Exposure duration is confounded with treatment-state labels.

## Repository map

The installable numerical core is in [src/rankcert/](src/rankcert/). Original module paths are compatibility entry points. Install with `python -m pip install -e .` (numerical core) or `python -m pip install -e ".[models]"` (model recipes). The public `rankcert.certify_cohort` workflow reports exact, outer-only or infeasible status; outer-only bounds need not be sharp. See the [public API and synthetic example](docs/PUBLIC_API.md).

| Path | Purpose |
|---|---|
| [research/rank_completion/](research/rank_completion/) | Exact hull and DP solvers, box comparison, missing-gene and alias audits |
| [research/shared_shift/](research/shared_shift/) | Shared-cutoff BA sweep and reference-assisted experiments |
| [research/contribution_audit/](research/contribution_audit/) | Classical solver, gap condition, solver comparisons and Khan benchmark |
| [research/base_study/](research/base_study/) | Source manifests, classifier reconstruction and auxiliary experiments |
| [research/watermelon/](research/watermelon/) | Cross-platform stress test |
| [scripts/](scripts/) | Historical staged analyses, data preparation and model experiments |
| [archive/](archive/) | Stopped graph and robust-margin research directions, preserved separately |
| [results/](results/) | Historical exploratory outputs and separately identified verified certification replay artifacts |

## Archived computational evidence

- Source solver comparison: 2,880 repeated sample–mask evaluations; hull, DP and chain agree within approximately 3.56e-15. At seven missing genes, exact accepted 225/720 versus 161/720 for the box relaxation. See [summary](research/contribution_audit/summary.json).
- Khan benchmark: four one-vs-rest tasks on the same 20 test profiles; 9,600 repeated score evaluations. See [benchmark protocol](research/contribution_audit/KHAN_BENCHMARK.md) and [recorded results](research/contribution_audit/khan_benchmark_results.json).
- Reference interval exactness and numerical replay: see [validation audit](research/contribution_audit/VALIDATION_AUDIT.md).
- External transfer and identifier reconciliation: see [alias audit](research/rank_completion/EXTERNAL_ALIAS_AUDIT.md). Complete-panel decisions can remain incorrect.

Mask repetitions are not independent biological observations. Conditional bounds are not statistical confidence intervals.

## Environment and checks

The historical exploratory environment is retained in [requirements.txt](requirements.txt). The verified fresh-checkout replay environment is Python 3.13.5 and [requirements-replay.txt](requirements-replay.txt); Khan uses Node 22.16.0.

From the repository root:

```bash
python -m venv .venv
# Activate the environment for your operating system.
python -m pip install -r requirements-replay.txt
python -m pip install --no-deps -e .
python tools/reproduce.py core --out local_runs/core
```

These checks are computational tests, not biological validation. See [release verification notes](docs/REPRODUCIBILITY.md) for provenance, input requirements and the distinction between archived and newly reproduced outputs.

## Reproducibility status

The archived research snapshot is commit [2648863b6f393c0be7b9c3b91b100a9c3d0d5681](https://github.com/fatsed/osimertinib-dtp-research/tree/2648863b6f393c0be7b9c3b91b100a9c3d0d5681). Raw expression files and some historical local outputs are not tracked. All four unified replay modes passed from fresh GitHub Actions checkouts of commit 7022d04cd268c02c82a1998efbdc861ae5652712. This covers the unified certification workflow, not all historical scripts or the entire manuscript.

Earlier development code: [historical response-ML snapshot](archive/legacy_response_ml/README.md). All historical branches and files remain intact during release preparation.

## Unified verification

See [input provenance](data/input_manifest.json), [replay instructions](docs/REPRODUCIBILITY.md) and [latest verification evidence](docs/REPLAY_2026-12-09.md). The archived Khan benchmark was reproduced exactly by direct function execution. Selected source and external GEO results were subsequently reproduced using retrieved code and checksum-matched uploaded data; see [replay evidence index](results/replay/README.md). Fresh checkout of the unified modes is verified. Historical outputs for Tables 5–8 have been recovered from the author's local archive, with selected checks recorded; durable authorized retention, full dependency review and formal release review remain open.

The [manuscript evidence map](docs/MANUSCRIPT_EVIDENCE.md) distinguishes tracked results, recovered historical evidence and remaining verification gaps.

## Fresh-checkout evidence (2026-12-09)

- [Core and Khan run](https://github.com/fatsed/osimertinib-dtp-research/actions/runs/48308904385)
- [Public GEO source and target run](https://github.com/fatsed/osimertinib-dtp-research/actions/runs/48308904580)
- [Immutable replay snapshot and file digests](results/replay/fresh-2026-12-09/provenance.json)
- [Stage 1 audit](docs/STAGE1_AUDIT.md), [remaining historical dependencies](docs/HISTORICAL_OUTPUT_DEPENDENCIES.md), [figure standard](docs/FIGURE_STANDARD.md)

The full replay JSON files and logs from the successful runs are committed separately from original historical evidence. No private data source is used by these workflows. Stage 1 remains open pending the historical evidence chain and retention/licensing review.

## Selectively preserved development evidence

The earlier public response-ML development scripts and numerical reports are now retained under [archive/legacy_response_ml](archive/legacy_response_ml/README.md), with source commit and exact original blob identities recorded. See [historical script checks](docs/STAGE1_FOLLOWUP_2026-12-09.md) and [release rights review](docs/RELEASE_RIGHTS_REVIEW.md). This preserves the tracked files of the pinned historical commit, not its full Git history or untracked inputs, and is not another active package or a new experiment. Stage 1 remains open.
