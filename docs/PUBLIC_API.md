# Public numerical API

The package is a computational research library, not a clinical prediction system. It certifies conditional decision invariance of a fixed affine classifier.

## Installation and scope

```bash
python -m pip install .
```

The numerical core imports only NumPy. Model fitting is optional (`python -m pip install ".[models]"`, adding SciPy and scikit-learn). For the complete research replay, use `requirements-replay.txt` and the commands in [REPRODUCIBILITY.md](REPRODUCIBILITY.md). The declared Python minimum is 3.10; the pinned research replay and wheel check target Python 3.13.5.

## Example (synthetic; not biological evidence)

```python
from rankcert import exact_bounds, certify_cohort

print(exact_bounds([2, -1], [0, float("nan")]))
# (0.0, 1.5)

report = certify_cohort(
    weights=[2, -1],
    bias=0,
    references=[[0, 1]],
    source_envelope=[0, 0],
    specimens=[[0, 1], [1, 0]],
    labels=[0, 1],
)
print(report["status"], report["cutoff"], report["ba_bounds"])
# exact (0.0, 0.0) (1.0, 1.0)
print(report["decisions"])
# [0, 1]
```

The score is the bias plus the dot product of weights with average ranks divided by panel length. Known ties and known expression order are preserved; missing entries are NaN. Infinite values are invalid. Every row must correspond to the same ordered feature panel; the caller is responsible for correct gene mapping and the frozen classifier.

`source_envelope` is an assumed interval on the reference score scale, not an estimated confidence interval. Reference completions and specimen completions are independent in the uncertainty model. Labels are required for empirical balanced accuracy, not for computing each score interval.

| Status | Interpretation |
|---|---|
| exact | The sufficient reference-gap condition establishes the full shared cutoff interval under the assumptions; empirical BA bounds are sharp in real arithmetic. |
| outer_only | Only an enclosing interval is established. Report conservative bounds, not necessarily attainable endpoints. |
| infeasible | The outer intersection is empty; BA and decisions are not returned as valid results. |

The classifier uses the strict rule score > cutoff. `calls` additionally abstains near either boundary (default tolerance 1e-9): 1 means certified positive, -1 certified negative, 0 abstention. Hence a score equal to the cutoff counts as negative for BA but receives an abstention in the conservative decision output. This is deliberate; BA bounds and acceptance counts answer different questions.

All numerical results are floating-point calculations rather than formal machine-verified arithmetic. Do not equate decision invariance with correctness, empirical bounds with sampling confidence intervals, or retrospective transfer with independent validation.
