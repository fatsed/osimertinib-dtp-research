# Code organization

Canonical code: src/rankcert/rank_completion.py (hull), reference.py (DP and box), classical.py (chain and gap), shared_threshold.py (event sweep), api.py (validated workflow). Original imports remain compatibility entry points. Floating-point arithmetic, not a formally verified solver.

The historical source model recipes now reside in src/rankcert/models.py. The two fitting variants differ in arithmetic and sample order, and remain distinct. Their old import names are retained. Do not merge the variants without numerical replay. Source and target runners and Khan remain in research/. Stopped graph and robust-margin work is physically separated in archive/. Historical scripts remain until dependency inventory is complete.

Private raw data and private repository files are not copied into this public repository. Earlier response-ml experiments use different endpoints. No manuscript changes or scientific results are implied. The four unified replay modes passed from fresh checkouts of commit `7022d04cd268c02c82a1998efbdc861ae5652712`; full historical experiment reproduction and publication rights remain open.

The source shared-shift and external alias runners now record cutoff exactness status; a failed sufficient condition is reported as conservative bounds, not sharp BA. The source and target unified runners were subsequently verified from fresh GitHub Actions checkouts; see [reproducibility](REPRODUCIBILITY.md) for the exact scope and reports.
