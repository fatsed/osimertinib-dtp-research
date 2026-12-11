# RankCert

*Exact Rank-Completion and Shared-Threshold Certification for Transcriptomic Classifiers: An Osimertinib Case Study*

This repository contains the code and experiments for my ongoing research on transcriptomic classifiers. I started with the problem of classifying osimertinib treatment states in non-small cell lung cancer (NSCLC), particularly drug-tolerant persister (DTP) cells.

The current work focuses on a question that came up during cross-study evaluation: how much can a classifier's decision change when some genes are missing or the decision threshold is uncertain?

RankCert computes score bounds over possible rank completions while preserving the observed expression order and ties. It also uses reference samples to constrain a shared decision threshold and calculate bounds on empirical balanced accuracy. The numerical methods and their assumptions are described in the [contribution audit](research/contribution_audit/CONTRIBUTION_AUDIT.md).

## Data

| Dataset | Use |
| --- | --- |
| [GSE193258](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE193258) | Main study: 36 profiles from four cell lines |
| [GSE255958](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE255958) | Cross-study stress test on nine previously inspected PC9 profiles |
| [Khan](https://intro-stat-learning.github.io/ISLP/datasets/Khan.html) | Additional computational benchmark |
| [MILE Stage I](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE13159) / [Stage II](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE13164) | Exploratory identifier-level computational validation; patient/center linkage and probe sequence equivalence unverified |
| [GSE150949](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE150949) | Exploratory cross-platform analysis |

Raw expression data are not included. See the [input manifest](data/input_manifest.json) for data sources and checksums.

## Running the code

For the figure review branch, start with the [reviewer quick start](docs/REVIEWER_QUICKSTART_2026-12-11.md), which separates package checks, computational replay, figure generation and remaining release gates.

The public package (version 0.1.0) requires Python 3.10 or later.

```bash
git clone --branch review/rankcert-final-integration-2026-12-10 https://github.com/fatsed/osimertinib-dtp-research.git
cd osimertinib-dtp-research
python -m pip install -e .
```

For new exact-certification work, explicitly use the rational API on this integration branch:

```python
from fractions import Fraction
from rankcert.rational import rank_bounds, certify_cohort

assert rank_bounds([2, -1], [0, None]) == (Fraction(0), Fraction(3, 2))
report = certify_cohort([2, -1], 0, [[0, 1]], [0, 0],
                        [[0, 1], [1, 0]], [0, 1])
assert report["status"] == "exact"
assert report["decisions"] == [-1, 1]
```

The existing top-level `rankcert.exact_bounds` and `rankcert.certify_cohort` remain floating-point interfaces for historical replay. Do not interpret their status or function names as machine-exact arithmetic. See the [numerical API](docs/PUBLIC_API.md) for boundary conventions and the scope of `outer_only` results.

For the computational replay, use a fresh Python 3.13.5 environment:

```bash
python -m pip install -r requirements-replay.txt
python -m pip install --no-deps -e .
python tools/reproduce.py core --out local_runs/core
```

The source, target and Khan experiments can also be run through the same script. The Khan replay uses Node.js 22.16.0. Instructions and input requirements are in [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

## Repository structure

```text
src/rankcert/    Numerical methods
tests/           Regression tests
tools/           Reproduction scripts
research/        Experiments and method development
data/            Input manifests
results/         Experimental results
docs/            Documentation
scripts/         Earlier analyses
archive/         Previous research directions
```

Earlier experiments are kept separately from the current implementation so that the development history remains accessible.

## Notes on the research

In the archived comparison, the hull, dynamic programming and classical chain solvers agreed within numerical tolerance across 2,880 sample–mask evaluations. At seven missing genes, the exact bounds certified 225 of 720 decisions, compared with 161 for the box relaxation ([results](research/contribution_audit/summary.json)).

All four unified replay modes passed fresh-checkout verification on 9 December 2026. This does not cover every historical training or auxiliary experiment.

The results concern decision stability, not necessarily correct predictions. Repeated masks are not independent biological observations. The shared-threshold bounds depend on the reference envelope and independent-completion assumptions; an outer bound is not necessarily sharp or feasible. Treatment duration is confounded with treatment-state labels, and independent biological validation of DTP classification remains open. The method uses established scheduling mathematics and does not claim a new general scheduling algorithm. The recommended exact-certification path uses rational arithmetic for represented inputs; legacy floating-point results are preserved separately. The disconnected-set solvers remain research implementations. This integration branch is a review candidate, not a released or clinically validated method.

## Further reading

- [Numerical API](docs/PUBLIC_API.md)
- [Reproducibility and verification](docs/REPRODUCIBILITY.md)
- [Manuscript evidence map](docs/MANUSCRIPT_EVIDENCE.md)
- [Research history](docs/RESEARCH_EVOLUTION.md)
- [Release and licensing notes](docs/RELEASE_RIGHTS_REVIEW.md)

The manuscript is still in preparation. Licensing and redistribution permissions are under review; no project license has been granted.
