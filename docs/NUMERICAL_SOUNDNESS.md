# Stage 2: exact arithmetic (research candidate)

Issue #10. Base commit: e26b01bbcc82d3ec6cf23a35c921e80498ebe6d8.

The opt-in module rankcert.rational does not replace the existing floating-point API. It uses exact Fraction arithmetic for the supplied coefficients, observations and cutoffs. Finite Python floats are interpreted as their exact binary values, not as decimal literals; use Fraction("0.1") for an exact decimal rational. Convert NumPy arrays to Python lists before calling; missing values are None or Python float NaN. This does not certify preprocessing, fitted coefficients against an ideal mathematical estimator, or measurement error.

## Method and assumptions

The score solver specializes classical density pooling for the chain of observed tie blocks plus missing singletons. It preserves observed order and ties, allows new ties, and returns attained exact extrema. The scheduling argument and tie-refinement reduction are in research/contribution_audit/CONTRIBUTION_AUDIT.md. Sorting and pooling require O(p log p) arithmetic/comparison operations and O(p) stored objects, not a bit-complexity bound for arbitrary rational inputs. Exact fractions may increase runtime and memory; measure this before recommending production use.

The half-gap bound uses midpoint ties between adjacent interchangeable strict completion units, yielding J/2. This requires average ranks and permission to introduce new ties. Grouping observed values once avoids repeated full-array scans. Under independent reference completions, if every half-gap bound is <= source envelope width, the intersection of outer intervals is exact. An empty outer interval proves infeasibility; a nonempty outer-only interval need not contain any truly feasible cutoff. The exact disconnected fallback remains research issue #7 and is not integrated here.

BA is conditional on independent attainable score endpoints and a shared cutoff, with positive iff score > cutoff. Event sweep uses exact rational comparisons and integer counts. On an outer-only cutoff interval BA bounds are conservative rather than necessarily sharp; they do not establish feasibility. Decisions at equality are negative under the declared strict positive convention. This is not a statistical confidence interval or a biological generalization claim.

## Verification

Local execution on 2026-12-10: four unittest methods passed, including 123 small rank-completion cases (dense weak-order enumeration, p <= 5), 200 finite-score BA cases (Cartesian product oracle), cancellation, nonfinite input rejection and cutoff boundary/status checks. These are generated computational cases, not biological observations. Local test time is not a scalability benchmark.

Run after installing the package:

    python -m unittest discover -s tests -p test_rational.py -v

The deliberately extreme cancellation example weights (2**54,1,-2**54), all observed tied, bias -1/4 has exact score 5/12. This regression is not evidence of actual cancellation in the biological models.

Outstanding: fresh-checkout CI, actual-data replay against historical counts, end-to-end input provenance, runtime/bit complexity, and independent larger benchmark evaluation. No historical results or models changed. No global novelty claim.

## Integration follow-up (2026-12-11)

The historical outstanding list above predates integrated replay and rational real-data audits; consult [scientific freeze candidate](SCIENTIFIC_FREEZE_CANDIDATE_2026-12-10.md), [final processed-input replay](FINAL_PROCESSED_INPUT_REPLAY.md), and [disconnected certificate review](DISCONNECTED_CERTIFICATE_REVIEW_2026-12-11.md). The latter records an independent joint synthetic oracle and a conservative arithmetic-versus-bit-cost distinction. The disconnected fallback remains research-only; the public rational path can return outer_only. No change to historical results or public numerical semantics.
