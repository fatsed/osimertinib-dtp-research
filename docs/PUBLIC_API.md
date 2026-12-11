# Public numerical API

The package is a computational research library, not a clinical prediction system. It certifies conditional decision invariance of a fixed affine classifier.

## Installation and scope

```bash
python -m pip install .
```

The numerical core imports only NumPy. Model fitting is optional (`python -m pip install ".[models]"`, adding SciPy and scikit-learn). For the complete research replay, use `requirements-replay.txt` and the commands in [REPRODUCIBILITY.md](REPRODUCIBILITY.md). The declared Python minimum is 3.10; the pinned research replay and wheel check target Python 3.13.5.

## Choose the numerical contract

Use `rankcert.rational.rank_bounds` and `rankcert.rational.certify_cohort` for new exact-certification calculations on this review branch. Use top-level imports only when intentionally reproducing the legacy floating-point interface. They are not interchangeable; neither implementation silently converts the other’s decision conventions.

| Contract | Rational (recommended) | Legacy top-level |
|---|---|---|
| Arithmetic | Exact `Fraction` for represented inputs | IEEE floating point; rounding not certified |
| Decision encoding | +1 positive, -1 negative, 0 abstain | Same encoding, conservative tolerance |
| Equality at cutoff | Negative if upper score <= lower cutoff | `calls` abstains at the boundary |
| Reference-gap gate | Tie-aware half-gap | Legacy `gap_bound` |
| Returned BA | Shared bounds | Shared and independent bounds |
| Nonempty `outer_only` | May hide infeasibility; bounds conditional on feasible completions | Same logical limitation, plus numerical rounding |

Inspect `status` before interpreting results. `exact` refers to the established cutoff-set geometry under the model assumptions; only the rational path also computes in exact represented-input arithmetic. Do not report outer-only decisions as evidence that the reference constraints are feasible.

## Legacy example (synthetic; not biological evidence)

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

The functions imported from `rankcert` above use floating-point calculations rather than formal machine-verified arithmetic. The opt-in rational module below uses a different numerical contract. Do not equate decision invariance with correctness, empirical bounds with sampling confidence intervals, or retrospective transfer with independent validation.

## Recommended rational API (integration review candidate)

`rankcert.rational` is available alongside the unchanged legacy API. It does not replace top-level imports. Its score bounds and BA use exact Fraction arithmetic for represented inputs, not for measurement or model-fitting uncertainty. The legacy independent-cutoff BA field is not part of this rational return contract.

```python
from fractions import Fraction
from rankcert.rational import rank_bounds, half_gap_bound, certify_cohort

assert rank_bounds([2, -1], [0, None]) == (Fraction(0), Fraction(3, 2))
assert half_gap_bound([2, -1], [0, None]) == Fraction(3, 4)
report = certify_cohort([2, -1], 0, [[0, 1]], [0, 0],
                        [[0, 1], [1, 0]], [0, 1])
assert report["status"] == "exact"
assert report["decisions"] == [-1, 1]
assert report["ba_bounds"] == (Fraction(1), Fraction(1))
```

Use Python integers, Fraction, or finite Python floats (interpreted as exact binary rationals); missing observations are None or Python float NaN. Convert NumPy values to supported Python scalars. For decimal intent use Fraction("0.1"). Both classes and nonempty references are required for cohort certification. Existing observed ties remain fixed, and missing observations may form new ties. Rational decisions use +1/-1/0 for positive/negative/abstain, respectively; a score equal to the cutoff is negative, with no floating tolerance. The top-level API's existing `decisions` coding and tolerance are not silently changed.

The half-gap test is sufficient, not necessary. For `outer_only`, the returned BA enclosure is conservative, and a nonempty outer interval does not establish feasibility. The disconnected union and successor implementations in `research/rank_completion` and the scaled-integer benchmark implementation remain research code, not public API guarantees. See [numerical soundness](NUMERICAL_SOUNDNESS.md) and the [contribution audit](../research/rank_completion/FINAL_CONTRIBUTION_AUDIT_2026-12-10.md). Final release remains subject to fresh-checkout CI, archival and rights review.
