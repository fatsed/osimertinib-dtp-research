# MILE eligibility gate (issue #12)

Official GEO: [GSE13159](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE13159) (Stage I, 2,096 profiles, GPL570), [GSE13164](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE13164) (Stage II, 1,152 profiles, GPL7473), [GSE13204](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE13204) (SuperSeries containing both). Haferlach et al. (2010), DOI [10.1200/JCO.2009.23.4732](https://doi.org/10.1200/JCO.2009.23.4732), describes Stage II as prospective validation; GEO's Stage II summary has retrospective wording. Verify design and sample identity before treating stages as independent.

This inventory streams compressed series-matrix headers until the expression table start marker; no expression rows are parsed. Gzip/network buffering may read beyond the marker. The header digest covers decompressed bytes through the marker, not the entire matrix. No raw individual identifiers are published; class/sample-type counts and candidate field summaries are aggregated. A missing identity field does not establish independence. No model, mapping, split, endpoint or reference envelope is approved.

Run: python research/independent_benchmarks/mile_metadata.py --out local_runs/mile/metadata.json

Local direct GEO retrieval was blocked by DNS; the workflow is intended to execute against official GEO. Results are pending, not fabricated. If the metadata lacks patient/center grouping, retain the limitation and seek a documented grouping source or select another benchmark. Do not select a task based on test performance.
