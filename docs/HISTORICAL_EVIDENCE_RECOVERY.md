# Historical evidence recovery — 2026-12-09

The author supplied a local historical archive from the earlier canonical working tree (local commit c397b1f, as reported by the author's terminal). The archive was inspected outside GitHub. This note records the recovery and checks, not a fresh rerun or a claim that the archive bytes are already committed.

- Original archive SHA-256: 29c5fca12ef042e37aacf28e6f012bef47dcbef97daee7b656487ba230851442.
- 193 actual files and two directory-marker entries (195 entries initially counted as files); historical metadata and outputs from stages 15–17, 27–28, 31, 34–36, 38–39 and 47–49 were recovered.
- 23 explicitly mapped SHA-256 dependencies between recovered artifacts were checked and all 23 matched. Across the recovered JSON records, 94 occurrences of digests matched recovered file bytes, covering 55 distinct files. This is not a full dependency audit: script hashes, raw inputs, processed matrix hashes and other links still need verification.
- Original output bytes remain separate from the fresh certification replay snapshot. The earlier rankcert_uploaded_replay.json and rankcert_mask_replay.json were not located in this archive.
- The accompanying Word document is the earlier manuscript, titled "Robustness of Transcriptomic Osimertinib Treatment-State Classification Across NSCLC Cell Lines and Studies". It is not the current Exact Rank-Completion draft. Its contents were not uploaded or revised.
- The archive includes a local-path-bearing inventory file. Basic pattern checks identified no email addresses or obvious token/private-key patterns, but this is not a complete privacy or redistribution audit. The original archive has not been transferred to the public repository.

## Recomputed historical counts (from recovered prediction CSVs, without retraining)

| Stage / selector | Method | Correct | BA | DTP TP | Control FP | Acute FP |
|---|---|---:|---:|---:|---:|---:|
| 28 | raw LR500 | 26/36 | 0.791667 | 12 | 3 | 7 |
| 28 | rank ANOVA LR100 | 28/36 | 0.833333 | 12 | 2 | 6 |
| 28 | dual-contrast LR100 | 31/36 | 0.895833 | 12 | 0 | 5 |
| 28 | Control-only LR100 | 22/36 | 0.708333 | 12 | 2 | 12 |
| 28 | Acute-only LR100 | 32/36 | 0.916667 | 12 | 1 | 3 |
| 35 / dual | class-conditional shrinkage | 30/36 | 0.875 | 12 | 1 | 5 |
| 38 / dual | contrast-protected | 33/36 | 0.9375 | 12 | 0 | 3 |
| 38 / dual | GroupDRO-style | 31/36 | 0.895833 | 12 | 0 | 5 |
| 38 / dual | source covariance shrinkage | 16/36 | 0.520833 | 9 | 9 | 8 |
| 39 / Acute-only | baseline | 6/9 | 0.5 | 0 | 0 | 0 |
| 39 / Acute-only | protected | 6/9 | 0.5 | 0 | 0 | 0 |
| 39 / dual | baseline | 7/9 | 0.666667 | 1 | 0 | 0 |
| 39 / dual | protected | 6/9 | 0.5 | 0 | 0 | 0 |
| 49 | protected fixed zero | 29/32 | 0.925 | 12 | 0 | 3 |
| 49 | relative rank zero | 26/32 | 0.75 | 6 | 0 | 0 |
| 49 | relative rank nested OOF | 29/32 | 0.875 | 9 | 0 | 0 |

The Stage 49 cohorts have equal class counts across folds, so pooled BA equals the mean fold BA here. These retrospective counts agree with the earlier manuscript's displayed tables 4–7. Current draft numbering remains unverified. This is arithmetic reconciliation of historical predictions, not model refitting, external validation, or a scientific novelty assessment.

## Remaining gates

Preserve the recovered originals in an authorized storage location with their exact hashes; review privacy and redistribution before public transfer; verify the full dependency chain and source-code hashes; locate the current Word draft and the earlier replay artifacts; complete retention and licensing review before archiving legacy repositories. Stage 1 remains open.
