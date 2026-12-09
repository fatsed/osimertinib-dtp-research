# Preliminary release rights review — 2026-12-09

Status: **open**, not a license grant or permission to redistribute every input.

| Material | Observed status | Release policy |
|---|---|---|
| Canonical project code and public response-ML legacy code | No explicit license file identified in inspected default-branch trees; selected public files preserved at author direction | Confirm authorship, supervisor/institutional or contributor rights and third-party copied code before choosing a project license |
| Python/Node dependencies | Package manifests and tested versions recorded; full transitive and bundled license inventory not completed | Do not vendor third-party code or declare blanket compatibility. Review exact versions and attribution before release |
| Public GEO inputs | NCBI GEO imposes no restrictions on use/distribution but notes possible submitter IP claims | Cite original studies and GEO accessions; retrieve from public source with pinned checksums; do not distribute raw copies unless rights reviewed |
| Khan input data | ISLP documents dataset and original citation; package licensing is not itself proof of unrestricted redistribution of original dataset | Retain source links and exact four Git blob identifiers; review dataset-specific rights before republishing raw CSV files |
| Historical recovered ZIP | Local-path-bearing files; full redistribution review incomplete | Preserve original privately; publish only reviewed, authorized derived evidence |
| Private legacy repositories and data | Private access must remain unchanged | No private content in public repo without separate explicit permission and review |

References checked:
- GitHub licensing guidance: https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/licensing-a-repository
- NCBI GEO disclaimer: https://www.ncbi.nlm.nih.gov/geo/info/disclaimer.html
- ISLP Khan dataset: https://intro-stat-learning.github.io/ISLP/datasets/Khan.html

No project license was selected on the author's behalf. No raw data, manuscript, or private legacy source was published by this review. The currently verified public-input replay remains distinct from redistribution approval. Complete the inventory and obtain necessary permissions before a formal release or archive closure.
