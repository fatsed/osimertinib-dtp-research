# Editorial suite: computational integrity and final review gate

Review branch only. Integration baseline `0c9ecdb6a577e851d0f3231e5e7514048cc9bae1`. The full Git tree comparison at `4975d9c7563f1ede779a9f564235057cadbcecf7` found 170 added files, no modified or deleted baseline blobs, and no changes in src, tests, research, data, scripts, archive, package metadata or dependency requirements. The new lock covers 337 computational files. It is a scoped audit, not a new scientific freeze or license decision.

## Reproduction and verification

From a checkout of the figure branch:

```bash
python tools/verify_editorial_suite.py --report local_runs/editorial-verification.json
```

The verifier reads committed files only, checks Git blob and SHA-256 identities, validates the 21 exports and PNG resolution, audits benchmark denominators and BA containment, distinguishes the 672-profile primary MILE audit, 640-profile reference sensitivity and 674-profile historical mask protocol, and checks the platform-stress caption against the archived affine report. Run the original renderer separately in a new directory with Python 3.13.5, Matplotlib 3.10.8, NumPy 2.3.5, Pillow 12.3.0 and Liberation Sans:

```bash
python tools/plot_editorial_suite.py --out local_runs/editorial-fresh
```

Do not overwrite historical artifacts. The figure renderer uses a distinct environment from the historical exploratory requirements.txt and the verified computational replay requirements-replay.txt. The replay lock is a version snapshot, not a complete hash/OS lock. These environments must not be silently unified.

Render workflow [48860272490](https://github.com/fatsed/osimertinib-dtp-research/actions/runs/48860272490) succeeded and preserved outputs at `4975d9c7563f1ede779a9f564235057cadbcecf7`. The subsequent bot-generated HEAD verification reported action_required with no jobs, not an observed numerical failure. The new read-only audit workflow performs no branch writes and retains a report artifact.

## Remaining gates

- Review actual PDF at manuscript placement, including caption interpretation and schematic vs quantitative distinctions; no automatic assertion of publication quality.
- Reconcile the current manuscript against the frozen results (issue #21); the earlier evidence map includes outdated draft numbering and cannot be used as current numbering.
- Keep issue #12 open for patient/center linkage and probe sequence equivalence; no clinical independence assertion.
- Complete issue #20 full-text/citation-chain novelty review. No global priority claim.
- Review dependency licensing and authorship/redistribution rights under #21. No license selected, no private raw data or manuscript published.
- Final CI and author decision before merging or release. No changes to main or integration authorized by this audit.
