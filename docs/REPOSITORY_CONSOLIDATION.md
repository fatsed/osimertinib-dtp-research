# Repository consolidation

The canonical working repository for the current manuscript is `fatsed/osimertinib-dtp-research`. Its numerical implementation is in `src/rankcert`; experiment entry points and original evidence remain in `research` and `scripts`. No new scientific result is claimed by this organizational change.

## Retention decisions

| Repository / branch | Role |
|---|---|
| osimertinib-dtp-research / main | Single active manuscript codebase |
| release/final-research | Release-preparation history; retain |
| research/graph-certifiable-learning | Immutable research history; retain |
| osimertinib-response-ml | Earlier distinct endpoints and development evidence; no longer active for this manuscript |
| osimertinib-robust-ml | Earlier exploratory history; retain privately |
| osimertinib-cross-study-ml | Earlier exploratory history; retain privately |
| osimertinib-research-data | Private raw-data storage, not a second codebase |
| sensitivity-tail-learning | Separate research project; out of scope |

Previous main: c397b1f620009861d4bea5879388448799ec6629.
Release-preparation snapshot: 4ea5210da45b894a9f604f309449b82a4a679bba.
Original contribution snapshot: 2648863b6f393c0be7b9c3b91b100a9c3d0d5681.

No private files are copied into this public repository. Legacy repositories should be archived via GitHub settings after checking their dependencies; nothing is deleted. Historical scripts supporting manuscript Tables 5–8 must remain until their output and dependencies have been recovered. See [evidence map](MANUSCRIPT_EVIDENCE.md).

## Research lineage and preservation

See [research evolution](RESEARCH_EVOLUTION.md) for the scientific roles of earlier work and the consolidation policy. Archival is read-only preservation, not deletion. Do not merge private or unrelated histories into the public repository. The author-supplied historical archive has been recovered and inspected; see [recovery report](HISTORICAL_EVIDENCE_RECOVERY.md). Original bytes still require authorized durable storage.

## Open gates

- Completed: unified core, Khan, source and target fresh-checkout replay (commit 7022d04cd268c02c82a1998efbdc861ae5652712); full historical pipeline still unverified.
- Historical per-sample outputs recovered; preserve originals in authorized storage, verify remaining dependencies, and reconcile final figures. Diagnostic plotting is verified but is not final manuscript artwork.
- Review license and dependencies before a formal release.
- Scientific audit, independent novelty review, supervisor review and journal selection.

## Follow-up retention status

The complete tracked public development snapshot (144 files at the pinned commit) is now present in [archive/legacy_response_ml](../archive/legacy_response_ml/README.md), with identical Git blob IDs to the pinned public originals. The historical script lineage is documented in [Stage 1 follow-up](STAGE1_FOLLOWUP_2026-12-09.md). Private retention has started at the original access level and is incomplete. No repository, branch, tag or prior commit has been deleted or archived. Only canonical main is designated for active manuscript development; the original legacy repositories must remain available until the remaining dependency and rights gates close. See [rights review](RELEASE_RIGHTS_REVIEW.md).
