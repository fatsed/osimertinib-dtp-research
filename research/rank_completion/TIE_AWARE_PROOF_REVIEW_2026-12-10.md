# Independent mathematical review: tie-aware shared-threshold connectivity

2026-12-10. Refs #20, #7, #10, #6. Review of the existing theorem and rational implementation, not an assertion of priority or formal proof-assistant verification.

## Model and assumptions

Fix p >= 1, real weights w, intercept beta, a fixed feature panel, and exact observed comparisons (including ties). Missing observations may take arbitrary real values, including values equal to other missing or observed values. Observed equality blocks cannot split; distinct observed blocks cannot merge. All completions use average ranks normalized by p. Scores are f = beta + sum_j w_j r_j / p. With these assumptions the set S of attained scores is finite and nonempty. Every compatible ordered partition is realizable by keeping observed levels fixed and inserting values in the open gaps or outside the extremes.

## Lemma 1: attained extrema have no new ties

Treat each observed equality block as one indivisible unit and each missing feature as a singleton unit. In any completed tie group of N features, at most one observed block is present. Resolve its tie among units by choosing a uniformly random permutation of those units, while preserving order outside the group. For a unit of size a preceded by h features outside the group, its expected mean rank is h + (N-a)/2 + (a+1)/2 = h + (N+1)/2, precisely its tied rank. Every refinement is realizable, and linearity makes the tied score a convex combination of scores without new ties. Thus the min and max among all completions L,U are attained among refinements with no new ties. This proof does not require equal block sizes or positive weights.

## Lemma 2: adjacent swaps and midpoint ties

Orders without new ties are linear extensions of the observed-block chain plus unconstrained missing singletons. The adjacent incomparable-swap graph is connected: to transform an extension into a target, move the next required unit left across all intervening units until it is in its target position. An intervening unit must be incomparable (otherwise one of the two orders violates precedence). Repeat for the remaining suffix.

For adjacent incomparable units A,B with sizes a,d and total weights c,e, starting after h features, their weighted normalized contribution in order AB is [c(h+(a+1)/2)+e(h+a+(d+1)/2)]/p. Subtracting BA gives (a*e-d*c)/p. In the tied state both receive mean rank h+(a+d+1)/2, so its contribution is the exact arithmetic mean of the two order contributions. The tie is admissible: incomparable units cannot both be distinct observed blocks. No other ranks change.

Let M be the missing weights, and let (a_i,c_i) denote observed sizes and summed weights. Define J = 0 when M is empty, otherwise

    J = max(max(M)-min(M), max_{i,t in M}|a_i*t-c_i|) / p,

with the second maximum omitted for no observed blocks. The first term covers two missing singletons; the second covers one observed block and a missing singleton. Convexity in t permits evaluating only min(M),max(M), as in rankcert.rational.half_gap_bound. The computation uses grouping/sorting and a linear scan; bit complexity is not claimed.

## Theorem: tie-aware sufficient connectivity

Connect an attaining L order to an attaining U order by the swaps of Lemma 2. Insert each intermediate tie. Consecutive scores along this finite walk in S differ by at most J/2. If sorted S contained a consecutive gap larger than J/2, the walk from L to U would have to cross it in one step, a contradiction. Therefore maximum consecutive score gap g(S) <= J/2 (define g=0 for a singleton).

For a closed source reference envelope [a,b], the compatible cutoff set is T_r = union_{s in S} [s-b,s-a]. This follows by solving a <= s-t <= b for t. Equal-width intervals in ascending score order overlap or touch precisely when each successive gap is <= b-a; if any gap is larger, no interval can bridge it. Thus T_r is connected iff b-a >= g(S), and the computable sufficient test b-a >= J/2 implies T_r = [L-b,U-a]. For several references with independently selectable completions, T = intersection_r T_r. If every reference passes the test, this equals the outer interval intersection, which may be empty. Without independence the intersection is only an outer relaxation.

## Boundary examples (synthetic, not biological)

- Tight universal factor: p=2, w=(1,0), x=(0,missing), beta=0 gives S={1/2,3/4,1}, J=1/2, g=1/4. Envelope width 1/4 touches exactly, while width 1/10 yields three components. No uniformly smaller constant multiplying J suffices.
- Condition not necessary: p=3, w=(0,1,3), all missing, beta=0 gives S={5/3,11/6,2,7/3,5/2,8/3,17/6,3,10/3,7/2,11/3}. Direct exhaustive enumeration of dense weak-order labels gives g=1/3 but J/2=1/2. Width 1/3 is connected despite failure of the sufficient gate. Returning outer_only is conservative, not an error.
- Unequal unit size: w=(2,-1,3), x=(0,0,missing), scores {11/6,8/3,7/2}. The middle score is the midpoint and g=J/2=5/6. The size factor in the swap equation cannot be discarded.
- Strict-only completions invalidate the half factor in general: the p=2 example then contains only 1/2 and 1. Width 1/4 is insufficient. Quantized/bounded missing-value domains, forbidden new ties, cross-sample constraints or changing panel/weights are outside this proof.
- All known and constant-score cases have g=0 and point envelopes are allowed. Nonempty outer_only is not proof of feasible cutoff. Empty outer is proof of infeasibility.

## Implementation and claim boundary

Reviewed src/rankcert/rational.py: grouping preserves observed ties; the endpoint maximum implements J/2 with exact Fractions, and certify_cohort uses <= at the closed-envelope width boundary. No solver change needed for this result. A certificate is for the represented input values, not measurement validity or fitted-model uncertainty.

Adjacent-swap graphs of linear extensions are classical, e.g. The Graph of Linear Extensions Revisited, https://doi.org/10.1137/S0895480199352609, and Generating Linear Extensions by Adjacent Transpositions, https://www.sciencedirect.com/science/article/pii/S0095895683710312 (publication pages inspected). The graph connectivity argument is not an original contribution. Nor is interval overlap or elementary midpoint algebra. The candidate contribution remains their specific coupling to frozen affine rank completion and reference-compatible shared-threshold certification with exact/outer/infeasible semantics.

Targeted reading also confirms Song et al. (https://doi.org/10.1093/bib/bbaf666, methods equations 1-4) learn pairwise rank-profile concordance and neutralize unobserved comparisons. The scoring benchmark https://doi.org/10.1093/bib/bbaf684 (Missing genes impact on score stability, Figure 3 and Table 2) studies randomly removed genes with empirical score correlations/distances, not universal completion certificates. These establish prior rank and missingness work; neither is claimed to be a complete priority search. The sepsis threshold-transfer paper https://doi.org/10.1371/journal.pone.0357585 was located but publisher full text could not be opened; the Naive Credal Classifier 2 (https://www.jmlr.org/papers/v9/corani08a.html) is an additional important incomplete-data reliability comparator, abstract-level inspection only. Independent full-text and citation-chain review remains open. No new biological experiments or manuscript edits.
