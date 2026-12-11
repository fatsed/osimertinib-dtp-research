# Manuscript numerical reference — candidate, not manuscript sign-off

Source snapshot: 0d8fb0439132e752c233076878f51c7489954e6c. Six locked public summary files. 359 metric rows, with scope, condition, method, unit, count numerator/denominator and source path. Values for count-based rates are exact fractions; undefined selective error (no accepted cases) is blank with denominator 0, not zero. BA means are stored numerical summaries, not confidence intervals. Repeated cases/cohorts/configurations are not independent subjects. In platform stress, fixed counts include references (674) while shared counts exclude them (672). Historical all-profile masks across 1620 scenarios differ from the 48-stratum controlled-mask subset in FigS2. No inference about patient-level independence.

Generate or verify from the repository root:
```bash
python tools/export_manuscript_metrics.py --out local_runs/manuscript-metrics.csv
python tools/export_manuscript_metrics.py --check
```

The CSV is a cross-check aid; not final typeset tables. The existing test_manuscript_evidence.py checks source transcription against archived replay outputs. The new exporter adds a single source-indexed numerical lookup without retraining, changing old tables, or editing the manuscript.

## Figure mapping (provisional numbering)

| Candidate | Evidence |
|---|---|
| Fig1–3 | Synthetic schematic/weak-order and cutoff geometry; see proof review and figure documentation. Not biological examples. |
| Fig4 | Osimertinib/Khan fixed and reference-assisted CSV rows. Mean conditional BA endpoints, not uncertainty intervals for an estimated population accuracy. |
| Fig5 | Primary MILE 672 evaluation-only audit; separate 640 reference-sensitivity experiment; source-full platform stress. |
| FigS1 | Separate synthetic runtime/RSS reports, not included in this metric export. |
| FigS2 | Original 674-profile controlled-mask strata, 970,560 repeated cases; not the all-mask historical total or 672-profile primary analysis. |

Use the [editorial suite](../2026-12-11-editorial-suite/) and [prior evidence register](../../../docs/MANUSCRIPT_EVIDENCE_REGISTER_2026-12-11.md) for other evidence, including external transfer, scalability, historical auxiliary experiments and proof assumptions. The latest author-edited manuscript was not located in accessible files. No actual manuscript table/caption/claim has been approved by this export. Issue #21 remains open. Do not replace old draft numbering, publish a private manuscript, close rights review or merge to main.
