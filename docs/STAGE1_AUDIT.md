# Stage 1 repository audit — 2026-12-09

Audited main: 2ff4023ce56ec65ef9dd400a8b1ffae3f0861ea4. The release/final-research tip (4ea5210da45b894a9f604f309449b82a4a679bba) is an ancestor; main was one commit ahead and zero behind. The graph research branch is retained. No changes to algorithms or archived numerical results are implied by this audit.

## Evidence state
- The canonical repository contains the numerical core, original scripts, checksum manifest and unified replay runner.
- GitHub Actions reported no runs before this audit.
- The tracked source solver summary contains 2,880 cases (225/161, 151/89, 13/0, 0/0 exact/box accepted for 7, 10, 20, 30 missing genes), and 604/604 reference cases passing the sufficient condition. The shared summary independently records 604 feasible cohorts. These are archived summaries, not newly executed results.
- The target summary records 93/100 vs 100/100 genes, zero DTP recall and BA 0.5. The archived replay index records the two original JSON digests, but neither full JSON is tracked or available in the current execution workspace. Do not reconstruct these artifacts from the summary.
- The three earlier development repositories were inspected at their default branch trees. No exact matching filenames for the missing stage 27/28/34/35/38/39 outputs or stage48/49 output directories, nor byte-identical Python scripts, were found there. Similar endpoints are not substitutes. This is a filename/blob inventory, not a full semantic or historical dependency audit; archive approval remains pending.
- No private data or private repository contents were transferred. The separate research project was left unchanged.

## Environment
Direct Git network access in the audit runtime failed with a DNS error. The local installed versions are recorded in requirements-replay.txt, separate from the historical requirements.txt. This is a candidate fresh-install environment, not evidence of a successful fresh clone. The currently available workspace did not contain the two GEO archives or the two full replay JSON files. Earlier replay assertions remain attributed to their original records.

## Required closure evidence
1. Successful fresh-checkout core and Khan CLI logs tied to an exact commit; exact Khan input blob hashes.
2. Full checksum-matched source and target CLI reports, including all per-case artifacts and environment metadata.
3. Recover original Table 5–8 outputs and stage dependencies or rerun their original guarded pipelines; document discrepancies rather than substituting earlier studies.
4. Verify the full prior replay JSON digests against results/replay/README.md; review contents and redistribution rights before committing any recovered artifact.
5. Complete a semantic dependency and retention review, then archive legacy repositories without deleting refs; private data remains private.
6. License/redistribution review and figure/table provenance; no formal release tag before these gates.

Stage 1 remains open. Stage 2 has not begun.
