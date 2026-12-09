# Graph-constrained certifiable learning — Osimertinib research prototype

Status: exploratory algorithmic feasibility, not established novelty, not a trained classifier, not independent validation. The existing Osimertinib DTP studies and historical results remain unchanged.

## Run

From the repository root, in an environment with NumPy:

```sh
python research/graph_certifiable/order_forest_prototype.py
```

## Problem and assumptions

A fixed weighted gene-pair score is evaluated under missing genes. An edge (u,v,w) contributes +w when u precedes v in ascending expression order, and -w otherwise. The observed order is fixed and strict. The input is a simple graph with finite weights, unique observed vertex IDs, valid vertex IDs 0..n-1, no self-loops or duplicate undirected edges. The graph induced by missing vertices must be a forest. Expression ties, platform-specific gene transformations and numerical certification near zero are not handled by this prototype. Use integer weights for exact arithmetic in the small synthetic tests.

## Derivation

There are m+1 gaps in the observed order. For each missing vertex u, its observed-neighbor contributions define a unary cost A_u(g) at gap g. Root each missing-tree component. For an edge oriented from parent u to child v with weight w, the message at g is the minimum of:
- min_{h<g} D_v(h) - w
- D_v(g) - abs(w)
- min_{h>g} D_v(h) + w

The same-gap term is attainable because any orientation of a forest is acyclic; within each gap a topological order realizes the chosen edge orientations. Prefix and suffix minima make each message linear in m+1. Sum root minima and observed-only contributions. Maximize by negating weights and bias. Given the observed order, expected time O(n+|E|+k(m+1)) and memory O(n+|E|+k(m+1)) for k missing vertices. Floating-point outputs are not formally rounded interval certificates.

## Reproduction

See synthetic_reproduction.json. Counts describe score stability, not accuracy or correct biological labels. Timing is environment dependent.

## Research gates

1. Audit prior art: rank-pair classifiers, missing-feature robust optimization, certain predictions, tree-structured min-sum inference and constrained linear ordering. Tree DP alone may be standard; novelty is unverified.
2. Add explicit input validation, tie policy, numeric-safe certificates and independent correctness tests. Test cyclic graph alternatives.
3. Define a robust learning objective and fair forest-constrained model selection; compare ordinary pairwise ERM, independent box bounds, feature-deletion training and matched graph baselines. Evaluate coverage at matched selective risk and full-data accuracy.
4. Audit data: GSE193258 and GSE255958 are historical development only. Tahoe-100M and LINCS are candidate perturbation resources, not automatically DTP cohorts. Verify drug, duration, independent replicates, measurement compatibility, and predefine an untouched evaluation.
5. Stop if a prior method is equivalent or the proposed training offers no practical advantage. No target-based tuning or clinical prediction claims.

The primary application remains osimertinib-treated EGFR-mutant NSCLC. Acute versus DTP exposure duration is confounded in the historical source data.
