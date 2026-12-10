# RankCert

**Exact Rank-Completion and Shared-Threshold Certification for Transcriptomic Classifiers: An Osimertinib Case Study**

Research software for assessing the robustness of fixed rank-based classifiers when gene expression measurements are missing or the decision threshold is uncertain.

**Status:** Ongoing research · Public working version (0.1.0)

[Methods](#methodology) · [Datasets](#datasets) · [Results](#computational-results) · [Getting started](#getting-started) · [Documentation](#documentation)

## Overview

Transcriptomic classifiers can encounter incomplete gene panels and changes in score calibration across studies. RankCert investigates which decisions remain invariant under admissible completions of the missing ranks and how a shared, reference-constrained threshold affects empirical balanced accuracy.

The primary case study concerns osimertinib-associated treatment states in non-small cell lung cancer (NSCLC), focusing on drug-tolerant persister (DTP) cells versus control and acute-treatment samples.

The focus is computational certification rather than a new biological predictor or a clinical decision system.

## Methodology

1. **Rank completion.** Preserve observed expression order and ties and compute the minimum and maximum scores of a fixed affine midrank classifier.
2. **Solver comparison.** Compare a convex-hull specialization with dynamic programming, classical chain decomposition and a pairwise box relaxation.
3. **Shared-threshold certification.** Use reference samples and a fixed source envelope to constrain a common decision threshold. The sufficient gap condition determines when the enclosing interval is exact.
4. **Cohort evaluation.** Compute conditional empirical balanced-accuracy bounds under independent admissible specimen completions.

The public API distinguishes `exact`, `outer_only` and `infeasible` results. The hull method specializes established scheduling mathematics; no general scheduling novelty is claimed. See the [contribution audit](research/contribution_audit/CONTRIBUTION_AUDIT.md) for the derivation and assumptions.

## Datasets

| Dataset | Role |
| --- | --- |
| [GSE193258](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE193258) | Primary retrospective evaluation: 36 profiles across four cell lines; leave-one-cell-line-out DTP vs control + acute treatment |
| [GSE255958](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE255958) | Frozen cross-study stress test on nine previously inspected PC9 profiles |
| [Khan (ISLP)](https://intro-stat-learning.github.io/ISLP/datasets/Khan.html) | Separate computational benchmark: 63 training and 20 test profiles |
| [GSE150949](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE150949) | Exploratory pooled single-cell cross-platform stress test |

Input formats, provenance and expected checksums are documented in the [input manifest](data/input_manifest.json). Raw expression files are not distributed here.

## Computational results

| Evaluation | Archived finding |
| --- | --- |
| Solver agreement | Hull, dynamic programming and chain solvers agree within approximately 3.56e-15 across 2,880 sample–mask evaluations |
| Certification coverage | At seven missing genes, exact extrema certify 225/720 decisions versus 161/720 for the box relaxation |
| Khan benchmark | 9,600 repeated score evaluations across four one-vs-rest tasks on the same 20 test profiles |

Detailed evidence: [solver comparison](research/contribution_audit/summary.json), [Khan protocol](research/contribution_audit/KHAN_BENCHMARK.md), [Khan results](research/contribution_audit/khan_benchmark_results.json), [external identifier audit](research/rank_completion/EXTERNAL_ALIAS_AUDIT.md).

Certification coverage is not predictive accuracy. Repeated masks are not independent biological observations, and a certified decision may still be incorrect.

## Getting started

**Requirements:** Python 3.10 or later for the numerical package. The verified replay uses Python 3.13.5; the Khan workflow also requires Node.js 22.16.0.

```bash
git clone https://github.com/fatsed/osimertinib-dtp-research.git
cd osimertinib-dtp-research
python -m venv .venv
```

Activate the environment for your operating system, then install the numerical package:

```bash
python -m pip install -e .
```

For model-fitting recipes, use `python -m pip install -e ".[models]"`.

### Example

A synthetic two-feature example (not a biological prediction):

```python
from rankcert import exact_bounds

lower, upper = exact_bounds([2, -1], [0, float("nan")])
print(lower, upper)  # 0.0 1.5
```

For shared-threshold cohort certification, see the [public API documentation](docs/PUBLIC_API.md). The public implementation uses floating-point arithmetic and conservative boundary abstention.

### Reproduce the computational checks

In a fresh environment with the verified replay version of Python:

```bash
python -m pip install -r requirements-replay.txt
python -m pip install --no-deps -e .
python tools/reproduce.py core --out local_runs/core
```

The unified runner also supports `source`, `target` and `khan` modes. Follow the [reproducibility guide](docs/REPRODUCIBILITY.md) for their inputs, checksums and commands. Use a new output directory for each run.

## Repository structure

| Path | Contents |
| --- | --- |
| [`src/rankcert/`](src/rankcert/) | Installable numerical core |
| [`tests/`](tests/) | Regression tests |
| [`tools/reproduce.py`](tools/reproduce.py) | Unified replay entry point |
| [`research/`](research/) | Method development and evaluation |
| [`data/`](data/) | Input provenance and manifests |
| [`results/`](results/) | Archived and replayed computational evidence |
| [`docs/`](docs/) | Research documentation and reproducibility |
| [`scripts/`](scripts/) · [`archive/`](archive/) | Historical experiments retained for provenance |

`main` is the canonical working branch. Historical implementations and branches are retained as evidence, not alternative active packages.

## Reproducibility and limitations

The four unified replay modes passed from fresh checkouts on 9 December 2026. Verification covers the unified certification workflow, not the complete historical training and auxiliary-analysis pipeline.

- [Core and Khan verification](https://github.com/fatsed/osimertinib-dtp-research/actions/runs/48308904385) · [GEO verification](https://github.com/fatsed/osimertinib-dtp-research/actions/runs/48308904580)
- [Replay outputs and provenance](results/replay/fresh-2026-12-09/provenance.json) · [Historical evidence dependencies](docs/HISTORICAL_OUTPUT_DEPENDENCIES.md)

Certificates are conditional on the fixed classifier, feature mapping, admissible rank completions, reference envelope and product-completion assumptions. An outer interval need not be sharp or establish feasibility. Empirical bounds are not statistical confidence intervals.

Exposure duration is confounded with treatment-state labels. Independent DTP biological validation, predictive superiority and clinical utility have not been established. The Khan benchmark is not biological validation. Some historical outputs remain incompletely reproducible.

## Documentation

| Guide | Purpose |
| --- | --- |
| [Public API](docs/PUBLIC_API.md) | Inputs, output statuses and examples |
| [Reproducibility](docs/REPRODUCIBILITY.md) · [Replay verification](docs/REPLAY_2026-12-09.md) | Running and checking experiments |
| [Research evolution](docs/RESEARCH_EVOLUTION.md) · [Repository consolidation](docs/REPOSITORY_CONSOLIDATION.md) | Development history and archive policy |
| [Manuscript evidence map](docs/MANUSCRIPT_EVIDENCE.md) · [Figure standard](docs/FIGURE_STANDARD.md) | Evidence provenance and figures |
| [Publication roadmap](docs/PUBLICATION_ROADMAP.md) · [Release rights review](docs/RELEASE_RIGHTS_REVIEW.md) | Remaining review and release requirements |

## Research status and reuse

This repository accompanies an ongoing research manuscript. It is not a publication-ready release. Project licensing and redistribution permissions remain under review; public visibility is not a license grant.

The [previous detailed README](https://github.com/fatsed/osimertinib-dtp-research/blob/69fb984422ddbbc434999e99b23d48d27221358e/README.md) is preserved in Git history, including the original evidence links and archived research snapshot.
