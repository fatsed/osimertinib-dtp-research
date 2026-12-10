# Offline evidence replay (2026-12-10)

Refs #19. Twenty historical Actions artifacts from the tracked inventory have been preserved as their original ZIP bytes inside an owner-only archive. No access link or raw data is published here. Contact the author for authorized access; public redistribution remains subject to rights review (#21).

Bundle: RankCert_verified_evidence_2026-12-10.zip (66,306,269 bytes).
SHA-256: 3a79074af43bc2dca948bd98d5f6cc3d9a5b8776a7f4595dcc6d3c579087be7a.
The archive contains 20 original ZIPs in artifacts/ and local verification reports. The private copy's size and digest were verified by storage metadata. Maintain an additional offline copy as appropriate.

## Reproduce reported fixed-cutoff counts without Actions

From the integrated repository checkout, with the author-provided bundle extracted in a private directory:

```bash
python tools/verify_artifacts.py docs/release_artifact_inventory_2026-12-10.json /path/to/bundle/artifacts --out zip_check.json
python tools/audit_archived_cases.py /path/to/bundle/artifacts --out mile_recount.json
```

Both tools require only the Python standard library; choose new output filenames (they refuse overwrite). Verify the outer bundle digest before extraction. The first verifies all listed sizes, SHA-256 and ZIP CRC; the second independently re-counts all six MILE score-case archives, using signed integer numerators at cutoff zero, checks nesting and clean containment and compares counts per scenario. The recorded results are in archived_evidence_verification_2026-12-10.json. Repeated cases are not independent observations. Stored shared status counts are not independently certified by this replay.

## Historical input dependencies

The original mapping, frozen models and mask plans are preserved in the archive (artifact IDs 16414384701, 16414683704, 16415623098, 16418583695 respectively). Preserve the original ZIP filenames; do not overwrite archived outputs. For authorized reruns, after the verification above, extract each of these ZIPs separately into new local mapping, frozen, masks and pathway folders. The original scripts accept these local paths; historic Actions artifact downloads are not needed for the local commands. Obtain target matrix from the original GSE13164 GEO accession and use the checksum gates already in the benchmark code. Use the pinned Python environment and exact source commits as in the historical workflows, not mutable branch names. Example from the integrated checkout (paths below are local placeholders):

```bash
python -m pip install -r requirements-replay.txt
git worktree add --detach /path/to/pinned-rational 5ef5630c71fd980f708a4cb3182260ca9afdaa93
git worktree add --detach /path/to/pinned-disconnected 8a5ec526f5c8c63a4ec894c720b9ef8121c0791e
python research/independent_benchmarks/mile_masks.py run --mapping /path/to/mapping --models /path/to/frozen/models.json --matrix /path/to/target.gz --masks /path/to/masks/masks.json --model logistic --rational /path/to/pinned-rational/src/rankcert/rational.py --out /path/to/new-controlled-logistic
python research/independent_benchmarks/mile_pathway.py run --mapping /path/to/mapping --models /path/to/frozen/models.json --matrix /path/to/target.gz --masks /path/to/pathway/masks.json --model logistic --rational /path/to/pinned-rational/src/rankcert/rational.py --out /path/to/new-pathway-logistic
python research/independent_benchmarks/mile_disconnected.py --mapping /path/to/mapping --models /path/to/frozen/models.json --matrix /path/to/target.gz --rational /path/to/pinned-rational/src/rankcert/rational.py --disconnected /path/to/pinned-disconnected/research/rank_completion --out /path/to/new-disconnected
```

Repeat the two mask commands for linear_svm and nearest_centroid if doing a complete rerun. These commands mirror the historical workflow argument contracts; they have not been freshly executed in this archive audit. Full training/target input replay and environment lock remain open, and no full-cohort successor validation or publication approval is implied. Prior negative experiments remain unchanged.
