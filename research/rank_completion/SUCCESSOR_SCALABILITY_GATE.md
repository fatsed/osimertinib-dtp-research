# Successor and scalability gate (research only)

Decision: retain exact disconnected certification as a conditional methodological extension. No incremental benefit is demonstrated on the currently inspected Osimertinib cases. Do not promote it to production or claim global novelty, predictive gains, or independent biological validation.

## Algorithm and assumptions

For integer doubled-rank score numerators S and rational source endpoints a,b, let sigma(q) = min {s in S: s >= q}. The next feasible offset at or above t is max(t,sigma(t+a)-b), or absent if sigma is absent. A feasible offset >=t requires s-a>=t, and the leftmost point for that score is max(t,s-b), nondecreasing in s. For integer scores the search target can be rounded upward exactly. The implementation searches compatible next blocks, compresses exactly equal missing weights as multiplicities, and prunes using attained suffix extrema. This uses the classical sorted-missing/prefix minimum specialization; observed ties are preserved and new ties allowed. The connected shortcut uses the half-gap sufficient bound in numerator units. Shared-next advances to a reference's next feasible point whenever the current point is infeasible; no common point is skipped and positive jumps belong to a finite set of left endpoints. BA is constant on half-open event cells (strict positive convention), with the final endpoint checked separately. A witness per feasible cell suffices under independent reference/evaluation completions. No floating point approximation, shared biological missing-value constraints, or implicit conversion.

Ordered-set seek intersection has prior art (Veldhuizen, Leapfrog Triejoin, ICDT 2014, https://arxiv.org/abs/1210.0481). Do not claim general successor/branch-and-bound novelty. This prototype has exponential worst-case search, no proven output-sensitive or FPT guarantee, and can cache many states; the current cell BA implementation recomputes BA per cell (O(n^2) arithmetic outside successor queries), not the earlier O(n log n+c) union sweep. The two approaches have different outputs.

## Local checks (exact committed blobs)

python -m unittest discover -s tests -p test_threshold_successor.py -v

3 test methods passed, 240 seeded successor cases, 69,672 compatible completions, 3,360 queries, 71 connected shortcuts. 250 multi-reference BA cases (248 feasible, 2 infeasible). No assertion failures. Oracle enumerates compatible labelled weak orders and Cartesian evaluation score combinations. These are synthetic integer/rational tests, not biological validation.

## Guarded scalability probe

python research/rank_completion/benchmark_threshold_successor.py 4 6 8
python research/rank_completion/benchmark_threshold_successor.py 10 12 20

Single seed per size, one reference with four observed genes in three ordered blocks, distinct synthetic integer weights, four fixed evaluation score bounds, two source widths (0 and 250 numerator units). Linux isolated workers, 3s wall-clock cap including startup, 512 MiB virtual address-space cap, predefined size guard. Times reported are internal method seconds, not wall-clock timeout measurements. The baseline applies the same connected gate; otherwise it materializes the existing union DP. Both enumeration and DP evaluate a union with a simple candidate scan, not the optimized event sweep. One run per cell; no significance or universal speedup claim.

| missing | width | compatible enumeration (s) | gap-gated DP (s) | successor (s) | components if DP finished |
|---:|---:|---:|---:|---:|---:|
|4|0|0.046196|0.006830|0.003125|614|
|4|250|0.018681|0.000299|0.000198|1|
|6|0|timeout|0.224365|0.005906|2048|
|6|250|timeout|0.000342|0.000224|1|
|8|0|timeout|timeout|0.012768|unavailable|
|8|250|timeout|0.000175|0.000348|1|
|10|0|timeout|timeout|0.034282|unavailable|
|10|250|timeout|0.000185|0.000215|1|
|12|0|timeout|timeout|0.159332|unavailable|
|12|250|timeout|0.000180|0.000250|1|
|20|0|size guard|size guard|timeout|unavailable|
|20|250|size guard|0.000204|0.000238|1|

All completed outputs were [1/4,1]; no mismatch when more than one method completed. Large narrow cases without a completed baseline are not independently verified by this benchmark. All wide cases hit the connected gate, hence no exclusive speed advantage. Earlier exploratory run without isolated address-space cap was interrupted at larger sizes; retained observations: m=4,width=0 enumeration 0.019989s, DP 0.007285s, successor 0.003373s; m=6,width=0 enumeration 2.600161s (924,057 compatible orders), DP 0.395568s, successor 0.005493s; narrow m=8/10/12 DP and enumeration timed out, successor 0.016416/0.039704/0.197623s. The guarded rerun is the preferred reproducible probe. Timing differences reflect environment and different guard/baseline setup, not tuning.

## Real-data applicability (archived public evidence only)

Re-read all 604 rows of results/replay/fresh-2026-12-09/source/shared.json (blob 5cb69602e2803eb061afcef37efc6050beab4ac7); recomputed max(gap_bounds)/source-envelope width per record. Four lines, 151 records per line (1 clean, 50 each at 7, 10, 20 missing genes). Zero violations of old J and half-J conditions, zero infeasible shared cuts. Maximum ratios: H1975 0.0433020249447404; HCC2935 0.0698787088837156; HCC827 0.0793135151372343; PC9 0.05589340668793212. Thus all recorded feasible sets are connected conditional on the declared model and valid stored bounds. No incremental set or BA refinement from the disconnected fallback. Archived target external_alias.json (retrospective posthoc identifier audit): raw gap bounds max 0.04387721677278412, source width 1.4188859817133588, corrected gap bounds zero. Both reported exact; shared BA bounds raw [0,1], corrected [0.5,1]. No new external validation. Existing archived values are floating point; these analyses are not a raw-data replay or formal numerical certificate. No private data or manuscript was used or added.

Next gate: independent external validation and confounding analysis; avoid artificially shrinking source envelopes to manufacture a need for the fallback. If extending scalability, benchmark diverse attainable-score structures, tighter independent baselines and real justified missingness models with resource caps and repeats. Keep draft and no production change until reviewed.
