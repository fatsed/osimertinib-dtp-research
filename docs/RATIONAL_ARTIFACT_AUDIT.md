# Independent artifact audit — 2026-12-10

Actual downloaded ZIPs from https://github.com/fatsed/osimertinib-dtp-research/actions/runs/48561678727 were inspected locally. See artifact IDs and SHA-256 in the adjacent JSON. This is a post-run verification, not another model experiment.

Using Python Fraction on the serialized endpoints and exact clean scores: all 17,934 rows satisfy lower <= clean <= upper. Fixed-zero decisions match the exact strict-positive convention. Inward-rounding flags and each comparator's strict decisions match the CSV endpoint comparisons. No certified fixed-zero decision flips relative to the complete represented score. Exhaustive evaluation at cutoff endpoints and all enclosed score endpoints independently reproduces all 1,086 rational BA pairs and their shared decisions. The exact shared calls also agree with reported floating legacy calls on these cases. The original JS Khan hull endpoint maximum error is 6.1012306318275476e-15.

Recomputed exact source-control envelope: all 606 source/target outer cutoffs remain nonempty, with no changes in conditional interval BA bounds or decisions. Maximum cutoff endpoint change: 7.778028438334972e-16 (source), 3.018418848199644e-17 (target). Khan exact envelope not available in these artifacts. The gap assumption for recomputed cutoffs was not independently rechecked from raw weights. 

Historical fixed-zero solver counts 225/151/13/0 (source) and 2212/2077/1440/256 (Khan) match. Khan wrong certified decisions 16/1/0/0 match history; zero flips is not zero classification error. The repeated source shared-mask sample rows include four wrong fixed-zero certified decisions and corrected target includes three. These are repeated computational observations, not independent biological errors or samples.

Independent oracle: for each cutoff t in {a,b} union {l_i,u_i within [a,b]}, compute low BA by counting positive l_i>t and negative u_i<=t, and high BA by counting positive u_i>t and negative l_i<=t; take min and max. For fixed cutoff and independent completions this only needs attained extrema. All checks use exact rational arithmetic except reporting error magnitudes. No proof of the underlying rank solver or biological envelope validity is inferred from this replay.

No main changes or merge. Source/target weights still reconstructed from frozen recipes; binary equality to original archival fitted weights not established. 
