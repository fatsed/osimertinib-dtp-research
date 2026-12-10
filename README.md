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
| [GSE150949](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE150949) | Exploratory cross-platform analysis |

Raw expression data are not included. See the [input manifest](data/input_manifest.json) for data sources and checksums.

## Running the code

The public package (version 0.1.0) requires Python 3.10 or later.

```bash
git clone https://github.com/fatsed/osimertinib-dtp-research.git
cd osimertinib-dtp-research
python -m pip install -e .
```

For example, the following calculates the score bounds for a simple classifier with one missing feature:

```python
from rankcert import exact_bounds

exact_bounds([2, -1], [0, float("nan")])
# (0.0, 1.5)
```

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

The results concern decision stability, not necessarily correct predictions. Repeated masks are not independent biological observations. The shared-threshold bounds depend on the reference envelope and independent-completion assumptions; an outer bound is not necessarily sharp or feasible. Treatment duration is confounded with treatment-state labels, and independent biological validation of DTP classification remains open. The method uses established scheduling mathematics and does not claim a new general scheduling algorithm. The public implementation uses floating-point arithmetic.

## Further reading

- [Numerical API](docs/PUBLIC_API.md)
- [Reproducibility and verification](docs/REPRODUCIBILITY.md)
- [Manuscript evidence map](docs/MANUSCRIPT_EVIDENCE.md)
- [Research history](docs/RESEARCH_EVOLUTION.md)
- [Release and licensing notes](docs/RELEASE_RIGHTS_REVIEW.md)

The manuscript is still in preparation. Licensing and redistribution permissions are under review; no project license has been granted.
