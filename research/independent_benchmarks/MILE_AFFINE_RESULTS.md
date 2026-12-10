# First frozen MILE affine benchmark — 2026-12-10

Run https://github.com/fatsed/osimertinib-dtp-research/actions/runs/48567393191, code c1f4166cf336d121e7e07c4067a90a470e48854b. Source fit and target evaluation jobs both passed. Adjacent JSON parsed from actual logs; full models and score CSV retained as Actions artifacts. No new model selection or tuning. 

Source numeric QC: 1,211 profiles, 20,796 distinct candidate probes, 25,183,956 numeric fields, no nonfinite values or constant probes. Target QC: 674 profiles, 922 distinct mapped candidate probes, 621,428 numeric fields, no nonfinite values or constant probes. Original body digests verified. QC restricted to frozen candidate probes and eligible profiles, not all matrix cells.

| Universe | Model | Mapped genes | Clean target BA | Exact fixed-zero accepted | Mean exact width | Mean box width | Shared status | Shared BA width | Independent BA width |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| common | logistic | 100 | 0.976630 | 674/674 | 0.000000 | 0.000000 | exact | 0.225161 | 0.289547 |
| common | linear_svm | 100 | 0.967547 | 674/674 | 0.000000 | 0.000000 | exact | 0.235675 | 0.449192 |
| common | nearest_centroid | 100 | 0.968824 | 674/674 | 0.000000 | 0.000000 | exact | 0.373813 | 0.401907 |
| source_full | logistic | 45 | NA | 0/674 | 23.477228 | 26.709843 | exact | 1.000000 | 1.000000 |
| source_full | linear_svm | 45 | NA | 0/674 | 19.062332 | 21.527120 | exact | 1.000000 | 1.000000 |
| source_full | nearest_centroid | 45 | NA | 0/674 | 13.330592 | 14.334928 | exact | 1.000000 | 1.000000 |

Common panel: all 100 genes observed, all 674 fixed-cutoff calls certified (trivially point scores; not a missingness robustness result), 14/18/23 wrong calls respectively. Reference-assisted analysis on 672 evaluation profiles, two known-negative references, exact shared cutoff sets. Common shared BA interval widths smaller than independent cutoffs for every model; coverage 443/672, 381/672, 334/672, wrong 4/1/15 respectively. Source-full panel: same 45 observed and 55 absent features for all three models, zero fixed or shared coverage for all, BA bounds [0,1]. Clean target BA unavailable, selective error undefined, not zero. Exact intervals narrower than box but no coverage gain here. Preserve the negative result; do not select a different panel based on target outcomes. Exactness is conditional on the completion and envelope model, not clinical validity or an empirical transport guarantee.

No patient/center identity or sequence-level equivalence independently verified. Common panel uses historical disease-enriched availability, not random missingness. Controlled missingness, memory/scalability and novelty review remain separate tasks. Keep PR draft and main unchanged.
