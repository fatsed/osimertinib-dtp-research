# Synthetic scalability results — 2026-12-10

Run https://github.com/fatsed/osimertinib-dtp-research/actions/runs/48572318175, code b561063ba60a9abee1c722dbbc1de411f6dbaaa6. Successful job 149243395801; 210 distinct synthetic inputs and 1110 method-input rows. Exact integer equals Fraction for all 210 inputs. No strict fixed-zero decision disagreement for floating hull/chain/DP on tested inputs; inward rounding observed, so no general floating soundness claim. Box is a relaxation, not an exact comparator. 

At p=1000 median hull 0.606864 ms vs DP 43.0412515 ms (70.92x). At p=10000 integer 34.208504 ms vs Fraction 147.430439 ms (4.31x). At p=2000 box tracemalloc peak 101787092 bytes vs hull 164130 bytes; integer 726116 bytes. All reported RSS high-water increases are zero and absolute RSS is identical across methods at many dimensions, likely contaminated by inherited high-water from the parent process or baseline. Treat RSS comparisons as inconclusive, not evidence of equal total memory; use separate tracemalloc diagnostic only for this run. A clean independently launched process measurement remains needed for defensible process-memory claims. DP and box capped by protocol, not measured failures. Timings descriptive on one runner; synthetic stress test, not biological generalization. No novelty claim for classical scheduling. Cohort event scaling, bit-width stress, and disconnected-set experiments remain outstanding. 

| p | Method | Median ms | Max traced bytes | Max absolute endpoint error |
|---:|---|---:|---:|---:|
| 100 | hull | 0.127167 | 10202 | 1.3912e-15 |
| 100 | chain | 0.150274 | 9348 | 4.1216e-16 |
| 100 | dp | 1.653777 | 6939 | 4.1216e-16 |
| 100 | box | 0.093072 | 252774 | NA |
| 100 | rational | 1.347381 | 40676 | 0.0000e+0 |
| 100 | integer | 0.351388 | 30836 | 0.0000e+0 |
| 250 | hull | 0.204261 | 22352 | 1.7208e-15 |
| 250 | chain | 0.263639 | 15658 | 1.9383e-15 |
| 250 | dp | 5.280710 | 15605 | 1.9383e-15 |
| 250 | box | 0.808365 | 1585389 | NA |
| 250 | rational | 3.345449 | 99000 | 0.0000e+0 |
| 250 | integer | 0.849001 | 75256 | 0.0000e+0 |
| 500 | hull | 0.339531 | 42630 | 3.2106e-15 |
| 500 | chain | 0.439649 | 27608 | 1.6210e-15 |
| 500 | dp | 14.456008 | 30447 | 1.6210e-15 |
| 500 | box | 3.506616 | 6352442 | NA |
| 500 | rational | 6.401894 | 197944 | 0.0000e+0 |
| 500 | integer | 1.672098 | 153760 | 0.0000e+0 |
| 1000 | hull | 0.606864 | 83130 | 9.1903e-15 |
| 1000 | chain | 0.804839 | 53364 | 4.6410e-15 |
| 1000 | dp | 43.041252 | 60675 | 4.6410e-15 |
| 1000 | box | 13.262856 | 25433992 | NA |
| 1000 | rational | 13.132020 | 396300 | 0.0000e+0 |
| 1000 | integer | 3.331338 | 319640 | 0.0000e+0 |
| 2000 | hull | 1.142856 | 164130 | 2.0640e-14 |
| 2000 | chain | 1.535195 | 105564 | 8.2053e-15 |
| 2000 | box | 46.576397 | 101787092 | NA |
| 2000 | rational | 27.081846 | 793376 | 0.0000e+0 |
| 2000 | integer | 6.728597 | 726116 | 0.0000e+0 |
| 5000 | hull | 2.789480 | 407130 | 2.7211e-14 |
| 5000 | chain | 3.838819 | 262164 | 1.8172e-14 |
| 5000 | rational | 70.380815 | 2086356 | 0.0000e+0 |
| 5000 | integer | 17.112214 | 1947196 | 0.0000e+0 |
| 10000 | hull | 5.426861 | 806482 | 7.6827e-14 |
| 10000 | chain | 7.709169 | 523164 | 3.6313e-14 |
| 10000 | rational | 147.430439 | 4291752 | 0.0000e+0 |
| 10000 | integer | 34.208504 | 4020040 | 0.0000e+0 |

Adjacent JSON is log-derived, not byte-identical to original artifact. No merge.
