# Isolated RSS audit results — 2026-12-10

Run https://github.com/fatsed/osimertinib-dtp-research/actions/runs/48577717041, job 149262643302, code 474b4c00a00f3e350fead662440957d433ce838d. All 222 method/cell observations completed. Allocation control passed: baseline 37,412,864 bytes, touched allocation peak 70,971,392 bytes (33,558,528 byte increase), reset from 70,758,400 to 37,412,864 bytes. Previous inconclusive RSS run retained unchanged; use this audit for incremental resident peaks and original run for timing/tracemalloc.

| p | Method | Max post-reset increase (bytes) | Median increase (bytes) | Max absolute RSS (bytes) | Positive increments / 6 |
|---:|---|---:|---:|---:|---:|
| 100 | hull | 77824 | 73728 | 45699072 | 6 |
| 100 | chain | 12288 | 10240 | 45699072 | 6 |
| 100 | dp | 1748992 | 1744896 | 47353856 | 6 |
| 100 | box | 266240 | 221184 | 45821952 | 6 |
| 100 | rational | 57344 | 34816 | 45654016 | 6 |
| 100 | integer | 36864 | 28672 | 45649920 | 6 |
| 250 | hull | 81920 | 75776 | 45637632 | 6 |
| 250 | chain | 12288 | 8192 | 45633536 | 5 |
| 250 | dp | 1757184 | 1753088 | 47370240 | 6 |
| 250 | box | 1536000 | 1277952 | 47144960 | 6 |
| 250 | rational | 151552 | 75776 | 45756416 | 6 |
| 250 | integer | 90112 | 59392 | 45621248 | 6 |
| 500 | hull | 77824 | 73728 | 45690880 | 6 |
| 500 | chain | 8192 | 4096 | 45674496 | 4 |
| 500 | dp | 1765376 | 1763328 | 47349760 | 6 |
| 500 | box | 6823936 | 5515264 | 52408320 | 6 |
| 500 | rational | 335872 | 149504 | 45936640 | 6 |
| 500 | integer | 184320 | 124928 | 45662208 | 6 |
| 1000 | hull | 102400 | 73728 | 45637632 | 6 |
| 1000 | chain | 16384 | 4096 | 45690880 | 4 |
| 1000 | dp | 1806336 | 1781760 | 47382528 | 6 |
| 1000 | box | 25923584 | 20760576 | 71528448 | 6 |
| 1000 | rational | 712704 | 305152 | 46297088 | 6 |
| 1000 | integer | 466944 | 256000 | 46006272 | 6 |
| 2000 | hull | 192512 | 129024 | 45801472 | 6 |
| 2000 | chain | 81920 | 53248 | 45707264 | 6 |
| 2000 | box | 102256640 | 81788928 | 147730432 | 6 |
| 2000 | rational | 1544192 | 647168 | 47132672 | 6 |
| 2000 | integer | 966656 | 583680 | 46465024 | 6 |
| 5000 | hull | 458752 | 256000 | 46096384 | 6 |
| 5000 | chain | 286720 | 157696 | 45916160 | 6 |
| 5000 | rational | 3801088 | 1546240 | 49700864 | 6 |
| 5000 | integer | 2445312 | 1472512 | 48082944 | 6 |
| 10000 | hull | 909312 | 401408 | 46592000 | 6 |
| 10000 | chain | 434176 | 276480 | 46137344 | 6 |
| 10000 | rational | 7233536 | 3059712 | 53760000 | 6 |
| 10000 | integer | 4743168 | 2951168 | 50458624 | 6 |

At p=2000 the explicit pair-array box implementation increases peak RSS by at most 102,256,640 bytes, hull by 192,512 bytes, exact integer by 966,656 bytes and Fraction by 1,544,192 bytes across the six tested cells. At p=10000 the integer and Fraction maxima are 4,743,168 and 7,233,536 bytes. These are maxima across cells, not paired ratios for one input. The exact integer median increment at p=10000 is 2,951,168 bytes vs Fraction 3,059,712; distinguish median from maximum. Classical chain has lower measured incremental memory than hull at all tested dimensions. Absolute RSS includes imports, interpreter and prepared inputs. Counter granularity, allocator reuse, and runner environment matter. Zero increment is not zero allocated memory. The explicit quadratic box implementation is not a lower bound for all box algorithms. Synthetic input, one call per cell, not biological evidence or independent repetitions of the same cell. DP/box caps unchanged. No universal speed or memory claim, no new scheduling-theory claim. No merge.
