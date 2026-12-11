# RankCert

**Exact Rank-Completion and Shared-Threshold Certification for Transcriptomic Classifiers: An Osimertinib Case Study**

This repository contains the code and experiments for my ongoing research on the robustness of transcriptomic classifiers. I initially studied osimertinib treatment states in non-small cell lung cancer (NSCLC), with a particular interest in drug-tolerant persister cells. During cross-study evaluation, missing genes and uncertainty in the decision threshold became central problems in the analysis.

The current work examines how these uncertainties affect a fixed rank-based classifier. It computes attainable score bounds over compatible rank completions, uses reference samples to constrain a shared decision threshold, and derives conditional bounds on balanced accuracy. The exact-arithmetic implementation preserves the observed expression order and ties.

The manuscript is in preparation. The [current computational snapshot](https://github.com/fatsed/osimertinib-dtp-research/tree/25d0a9f99d653cce86ff1a9b8f33b0327dca87d7) includes the numerical implementation, experiments, tests and figure-generation code. The default branch retains an earlier computational version.

## Data and experiments

| Dataset | Purpose |
| --- | --- |
| [GSE193258](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE193258) | Osimertinib treatment-state classification across four cell lines |
| [GSE255958](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE255958) | Retrospective cross-study evaluation on nine previously inspected PC9 profiles |
| [Khan](https://intro-stat-learning.github.io/ISLP/datasets/Khan.html) | Additional benchmark using the original train/test split |
| [MILE Stage I](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE13159) / [Stage II](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE13164) | Exploratory computational validation across transcriptomic tasks |
| [GSE150949](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE150949) | Earlier cross-platform analysis |

Data sources and checksums are recorded in the [input manifest](https://github.com/fatsed/osimertinib-dtp-research/blob/25d0a9f99d653cce86ff1a9b8f33b0327dca87d7/data/input_manifest.json). Raw expression matrices are not distributed in this repository.

## Results

[![Fixed-cutoff and shared-threshold benchmark comparisons](https://raw.githubusercontent.com/fatsed/osimertinib-dtp-research/25d0a9f99d653cce86ff1a9b8f33b0327dca87d7/results/publication_candidates/2026-12-11-editorial-suite/Fig4_matched_benchmarks.png)](https://github.com/fatsed/osimertinib-dtp-research/blob/25d0a9f99d653cce86ff1a9b8f33b0327dca87d7/results/publication_candidates/2026-12-11-editorial-suite/Fig4_matched_benchmarks.pdf)

*Comparison of certification coverage and conditional balanced-accuracy bounds in the Osimertinib and Khan benchmarks. Figure prepared for the manuscript; numbering is provisional.*

The [figures](https://github.com/fatsed/osimertinib-dtp-research/tree/25d0a9f99d653cce86ff1a9b8f33b0327dca87d7/results/publication_candidates/2026-12-11-editorial-suite), [benchmark tables](https://github.com/fatsed/osimertinib-dtp-research/tree/25d0a9f99d653cce86ff1a9b8f33b0327dca87d7/results/publication_candidates/2026-12-11-benchmarks) and [numerical results](https://github.com/fatsed/osimertinib-dtp-research/tree/25d0a9f99d653cce86ff1a9b8f33b0327dca87d7/results/publication_candidates/2026-12-11-manuscript-metrics) are generated from archived research outputs.

## Running the code

Python 3.10 or later is required. To work with the reviewed computational snapshot, activate a fresh Python environment and run:

```bash
git clone https://github.com/fatsed/osimertinib-dtp-research.git
cd osimertinib-dtp-research
git checkout --detach 25d0a9f99d653cce86ff1a9b8f33b0327dca87d7
python -m pip install .
```

A small synthetic example with one missing feature:

```python
from rankcert.rational import rank_bounds

lower, upper = rank_bounds([2, -1], [0, None])
print(lower, upper)  # 0 3/2
```

The [reproducibility guide](https://github.com/fatsed/osimertinib-dtp-research/blob/25d0a9f99d653cce86ff1a9b8f33b0327dca87d7/docs/REVIEWER_QUICKSTART_2026-12-11.md) describes the separate environments for replaying experiments, running tests and regenerating figures. See the [numerical API](https://github.com/fatsed/osimertinib-dtp-research/blob/25d0a9f99d653cce86ff1a9b8f33b0327dca87d7/docs/PUBLIC_API.md) for input assumptions and certificate semantics.

## Repository structure

```text
src/rankcert/    Numerical methods
tests/           Regression tests and small-instance oracles
research/        Experiments and mathematical analyses
tools/           Replay and figure-generation scripts
results/         Archived results and figures
data/            Input manifests
docs/            Method and reproducibility notes
scripts/         Earlier analyses
archive/         Research history
```

## Research scope

A certified decision is invariant under the specified uncertainty model; it is not necessarily correct. The mathematical guarantees are conditional on the fixed classifier, compatible rank completions and reference-threshold assumptions described in the [proof review](https://github.com/fatsed/osimertinib-dtp-research/blob/25d0a9f99d653cce86ff1a9b8f33b0327dca87d7/research/rank_completion/TIE_AWARE_PROOF_REVIEW_2026-12-10.md). Conditional balanced-accuracy bounds are not confidence intervals, and an outer-only certificate does not establish threshold feasibility.

Repeated masks are not independent biological samples. Patient/center linkage and probe sequence equivalence in MILE remain unverified, and independent biological validation of DTP classification is still open.

The code and results are under review prior to publication. No project license has been granted; see the [rights review](https://github.com/fatsed/osimertinib-dtp-research/blob/25d0a9f99d653cce86ff1a9b8f33b0327dca87d7/docs/RELEASE_RIGHTS_REVIEW.md).
