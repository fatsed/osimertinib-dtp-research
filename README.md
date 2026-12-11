# RankCert — Transcriptomic Classifier Certification

*Exact Rank-Completion and Shared-Threshold Certification for Transcriptomic Classifiers: An Osimertinib Case Study*

**Research in progress · Manuscript in preparation · Computational review candidate**

How stable is a classifier's decision when genes are missing and the decision threshold is uncertain? This repository investigates that question for frozen affine, within-sample rank-based classifiers. The research began with osimertinib treatment-state classification in non-small cell lung cancer (NSCLC), including drug-tolerant persister cells. Its current focus is conditional robustness certification rather than the development of a new predictive learner.

## Method

- **Rank completion:** calculate attainable score extrema while preserving observed expression order and ties.
- **Shared threshold:** constrain a common cutoff using reference specimens and a source envelope. A tie-aware sufficient condition identifies when the feasible cutoff set equals its enclosing interval.
- **Cohort evaluation:** compute sharp conditional balanced-accuracy bounds when the shared cutoff set is exact and nonempty; otherwise distinguish conservative outer bounds and infeasibility.

The rational implementation uses exact arithmetic for represented inputs. The older floating-point interface remains available for historical replay. The method specializes classical scheduling mathematics; it does not claim a new general scheduling algorithm.

[Mathematical assumptions and proof review](research/rank_completion/TIE_AWARE_PROOF_REVIEW_2026-12-10.md) · [Numerical API](docs/PUBLIC_API.md) · [Scientific scope](docs/SCIENTIFIC_FREEZE_CANDIDATE_2026-12-10.md)

## Benchmarks

| Dataset | Role |
| --- | --- |
| [GSE193258](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE193258) | Osimertinib case study: 36 profiles across four cell lines |
| [GSE255958](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE255958) | Retrospective cross-study stress test: nine previously inspected PC9 profiles |
| [Khan](https://intro-stat-learning.github.io/ISLP/datasets/Khan.html) | Additional computational benchmark using the original train/test split |
| [MILE Stage I](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE13159) / [Stage II](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE13164) | Exploratory identifier-level validation across transcriptomic tasks |
| [GSE150949](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE150949) | Earlier exploratory cross-platform analysis |

Raw expression matrices are not distributed here. See the [input manifest](data/input_manifest.json) and [reproducibility guide](docs/REPRODUCIBILITY.md).

## Results and figures

[![Matched benchmark figure — author-review candidate](results/publication_candidates/2026-12-11-editorial-suite/Fig4_matched_benchmarks.png)](results/publication_candidates/2026-12-11-editorial-suite/Fig4_matched_benchmarks.pdf)

*Matched fixed-cutoff and reference-assisted comparisons. The figure is a manuscript candidate, not final journal artwork. Conditional BA bounds are not statistical confidence intervals.*

[All seven figure candidates (PDF, SVG, PNG)](results/publication_candidates/2026-12-11-editorial-suite/) · [Benchmark tables](results/publication_candidates/2026-12-11-benchmarks/) · [Source-linked numerical reference](results/publication_candidates/2026-12-11-manuscript-metrics/)

## Quick start

The review branch includes the rational API and reproducibility tools. The default branch is an earlier snapshot; use this branch for the current review candidate.

```bash
git clone --branch review/figure-typography-pilot-2026-12-11 https://github.com/fatsed/osimertinib-dtp-research.git
cd osimertinib-dtp-research
python -m venv .venv
# Activate the environment before installing.
python -m pip install .
```

Python 3.10+ is declared; an isolated Linux wheel installation and selected public/rational tests passed with Python 3.10 and NumPy 1.24.0. The research replay uses a separate Python 3.13.5 environment.

```python
from fractions import Fraction as F
from rankcert.rational import rank_bounds, certify_cohort

# Synthetic example, one missing feature.
assert rank_bounds([2, -1], [0, None]) == (F(0), F(3, 2))

result = certify_cohort(
    [2, -1], 0, [[0, 1]], [0, 0],
    [[0, 1], [1, 0]], [0, 1]
)
assert result["status"] == "exact"
assert result["decisions"] == [-1, 1]
assert result["ba_bounds"] == (F(1), F(1))
```

For the full computational replay, figure generation and evidence checks, follow the [reviewer quick start](docs/REVIEWER_QUICKSTART_2026-12-11.md). Use separate environments and new output directories. Historical top-level imports use floating-point arithmetic; inspect certificate status before interpreting results.

## Repository map

| Location | Contents |
| --- | --- |
| [src/rankcert/](src/rankcert/) | Numerical implementation |
| [tests/](tests/) | Regression tests and independent small-instance oracles |
| [tools/](tools/) | Replay, verification and figure-generation entry points |
| [research/](research/) | Scientific experiments and method development |
| [results/](results/) | Archived results and publication candidates |
| [data/](data/) | Input provenance and manifests |
| [docs/](docs/) | Proof, API, reproducibility and research documentation |
| [scripts/](scripts/) / [archive/](archive/) | Earlier analyses and retained research history |

## Scope and limitations

Certification concerns decision invariance, not necessarily correct predictions. The mathematical results assume a fixed feature panel and classifier, unrestricted real missing values, preserved observed order/ties, permitted new ties, and independent reference/evaluation completions. An outer-only interval does not establish feasibility. Repeated masks are not independent biological observations. MILE patient/center linkage and probe sequence equivalence are unverified, and independent biological validation of osimertinib DTP classification remains open. No clinical validity, predictive superiority or global priority claim is made.

## Status and reproducibility

The computational candidate has passed core and Khan replay, isolated package installation, and figure/metric integrity checks at the [reviewed snapshot](https://github.com/fatsed/osimertinib-dtp-research/commit/32301cdccb4765986d04264f8f143cc395be1242). Processed-input replay is documented separately; upstream raw preprocessing and all historical auxiliary analyses are not covered.

[Reproducibility](docs/REPRODUCIBILITY.md) · [Novelty review](docs/NOVELTY_FOLLOWUP_2026-12-11.md) · [Open review items](https://github.com/fatsed/osimertinib-dtp-research/issues)

The manuscript is in preparation and has not been published through this repository. Project naming, final artwork and publication rights remain under review. No project license has yet been granted; see [release and rights notes](docs/RELEASE_RIGHTS_REVIEW.md).
