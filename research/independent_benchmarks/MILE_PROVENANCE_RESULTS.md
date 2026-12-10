# MILE second gate: observed metadata and annotation results — 2026-12-10

Run: https://github.com/fatsed/osimertinib-dtp-research/actions/runs/48562065385 . Code commit 8de1ef02174079255767dd0ef8039cc1f7ca240a. The JSON is parsed from the actual successful job log, not a byte-for-byte copy of the artifact.

Predeclared AML versus ALL bone marrow endpoint: Stage I 501 AML and 710 ALL (1,211); Stage II 244 AML and 430 ALL (674). Peripheral blood sensitivity: 41 AML/40 ALL and 13 AML/6 ALL respectively, too small for the predeclared primary minimum of 50/class; no primary pooling. Both primary stages pass metadata counts, not full technical QC.

Relations: Stage I 1,864 profiles with nonempty relations, 2,436 unique per-profile "Reanalyzed by" entries; Stage II zero nonempty relations. No BioSample accession matched by the implemented scan in either stage. Single contact institute per stage, not a collection-center assignment. No patient join or center-based grouping established. The study design supports an independent validation cohort, but GEO identity and paper-to-release reconciliation remain unresolved. Supplement "CEL File Information N3248" was identified, not inspected. Do not interpret a zero cross-stage BioSample intersection as evidence when both sets are empty.

Annotation: GPL570 54,675 rows (54,613 non-control), GPL7473 1,480 rows (1,457 non-control). All 1,457 target non-control probe IDs occur in source; 1,273 have corroborating GenBank accession and a single source Entrez ID, representing 922 candidate genes, 700 with exactly one confirmed probe. These are candidate identifiers, not proof of probe-sequence or assay equivalence. Actual selected panel missingness has not been evaluated. Do not count unverified probes as observed. The custom target panel is disease-enriched by original design; platform shift is not random missingness and cannot be attributed solely to feature deletion.

Decision: primary class/specimen-count gate passes; provenance and sequence/annotation equivalence still pending. Training not authorized yet by this protocol. No performance seen. Keep PR draft. 
