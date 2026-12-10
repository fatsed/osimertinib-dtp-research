# MILE reference sensitivity: fixed archived models and disjoint holdout

Refs #26. Post-hoc exploratory analysis after the primary results, with selection rule logged in #26 before these results. No model fitting, new masks, target-score selection, best-reference search or source-envelope adjustment. From 428 original evaluation negatives choose 32 via SHA-256('rankcert-pool-v1|'+GSM). Exclude those and the original two known-negative references from a common holdout of 640 (396 ALL, 244 AML). Eight nested SHA-256 orderings ('rankcert-order-v1|'+seed+'|'+GSM), sizes 1,2,4,8,16,32, seed 0..7; size 32 deduplicated. Smaller sets may repeat. Original two-reference control on the same holdout. All 1,620 original model/mask scenarios retained; no patient/center independence assumption.

## Conservative universal tie-gap bound

At the existing exact numerator scale 2pD (D common denominator of represented weights and bias), write integer coefficients w_j. The original half-gap numerator is max of missing-weight range and |a*t-c| over observed blocks of size a and total weight c, for t at either missing-weight extreme. Without archived tie groups, bound every possible observed block by every subset B of known features. Then a*t-c = sum_{j in B}(t-w_j), whose absolute value is at most max(sum positive(t-w_j), -sum negative(t-w_j)). Evaluate both missing extremes and missing range. This bound is valid even when some of those subsets cannot be actual observed ties; it is conservative. If it is <= source-envelope width on the same integer scale, all possible observed tie groups pass the original sufficient gate. No need to infer ties from hidden clean scores. Exact common interval follows under independent completion assumptions and attained stored endpoints. Otherwise report outer_only unless the original archived reference-specific gate is available; empty outer implies infeasible. The optional clean-completion witness is retrospective only, not usable at real missing-input inference.

## Results

All 1,620 base masks passed the universal connectivity gate; all 68,040 scenario/reference configurations were exact and nonempty conditional on stored exact extrema. All had a retrospective clean witness. 43,545,600 repeated evaluation-case configurations, not new profiles. With 1/2/4/8/16/32 reference profiles mean certified decision coverage was 2.635/4.175/4.927/9.180/16.751/21.560 percent; original two-reference control 3.588 percent. Mean shared BA widths were 0.696654/0.693834/0.692221/0.681138/0.644837/0.628813. Coverage remains low and BA bounds broad even with 32; retain that limitation. Across the 378 model/family/k/size strata coverage ranges from zero to 0.776979; no universal practical benefit claim. In nested sets intersection can only shrink, so increased conditional certification is structurally expected; this is a sensitivity characterization, not evidence of calibration validity or increased predictive accuracy. Do not choose a reference count from these post-hoc outcomes for a confirmatory test.

## Reproduction

Verify the original ZIPs with tools/verify_artifacts.py first. Then run:

```bash
python tools/reference_sensitivity.py /path/to/artifacts --out reference_sensitivity.json
```

Python standard library. Output includes all 378 aggregate strata (no profile identifiers). Committed script blob matches local execution. Summary and full generated-report digest in results/mile_reference_sensitivity_2026-12-10.json. Historical tables, original held-out outcomes and manuscript unchanged. This is an endpoint-based replay, not a fresh raw-input solver run; full reproducibility and closest full-text novelty remain open. No clinical or independent biological validation claim.
