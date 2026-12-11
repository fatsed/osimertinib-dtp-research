# MILE mask atlas — author-review candidate

New figure architecture; no historical export replaced. Public input at 93d94ea7db66e1c462f34ce520db54ddbde433f2, blob 5322ddcd9d7f477474d83842b43796138f0aecd4: `research/independent_benchmarks/results/mile_controlled_masks_2026-12-10.json`. This is the original 674-profile controlled-mask audit (48 strata, 20,220 repeated cases per stratum, 970,560 total), including two references in fixed-cutoff counts; not the 672-profile evaluation-only primary audit, not the separate pathway or reference-sensitivity protocol. Shared BA width refers to the archived reference-assisted scenario results. Repeated masks are not independent profiles. BA widths are conditional deterministic enclosures, not confidence intervals. Exact means attained rank extrema in the archived protocol, not all-case independent rational validation. Coverage is not correctness. Scatter points are stratum-method aggregates, not individual patients; zero accepted implies undefined selective error (8 exact and 13 box strata omitted); no jitter. Heatmap scales are separate; pp denotes percentage points; positive values below 0.1 shown as <0.1. No clinical inference or new experiment. 

Reproduce SVG with Node.js:

```bash
node tools/plot_mile_mask_atlas.mjs research/independent_benchmarks/results/mile_controlled_masks_2026-12-10.json results/publication_candidates/2026-12-11-mile-mask-atlas/mile_mask_atlas.svg
```

Export vector PDF with CairoSVG; export PNG at 4134 x 2953 pixels, then set 600 dpi metadata with Pillow. 175 x 125 mm, Liberation Sans, 5.8–7 pt labels, 8 pt panel letters. Local PDF and PNG inspected; exact final journal placement and author approval pending. This GitHub commit contains the SVG and generator only; local PDF/PNG are separately delivered, not asserted committed. No core/CI/main changes.
