# Teal publication candidate suite — v3

The author agreed to replace blue/orange with deep teal (#2C6E6F), charcoal (#5E646B), and muted rust (#A65A3A) reserved for failures/infeasibility. Liberation Sans typography and v2 benchmark layout are retained. Comparator lines and marker shapes remain distinct. Scalability uses additional muted shades and distinct markers because six implementations must be distinguishable. Colors do not represent statistical significance or predictive correctness.

Four existing scientific figures are regenerated from the same verified evidence: matched benchmark, shared-threshold geometry, MILE certification and reference sensitivity, scalability and memory. See prior captions in PUBLICATION_FIGURE_CANDIDATES_2026-12-11.md and BENCHMARK_SCALE_FIGURE_CANDIDATES.md. No numeric result, mask, model, solver or earlier export modified. Figures are still candidates; manuscript numbering, conceptual framework and rank-completion artwork, journal-specific requirements, and final visual approval remain outstanding.

Reproduce on Ubuntu 24.04 with fonts-liberation and Matplotlib 3.10.8:

    python tools/plot_publication_teal.py --out local_runs/teal-v3

The workflow validates source/output hashes, SVG text font, PDF font presence and PNG width. It stores originals in results/publication_candidates/2026-12-11-teal-v3/ on the dedicated review branch. Font binaries not redistributed.
