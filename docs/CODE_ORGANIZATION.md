# Code organization

Canonical code: src/rankcert/rank_completion.py (hull), reference.py (DP and box), classical.py (chain and gap), shared_threshold.py (event sweep), api.py (validated workflow). Original imports remain compatibility entry points. Floating-point arithmetic, not a formally verified solver.

The historical source model recipes now reside in src/rankcert/models.py. The two fitting variants differ in arithmetic and sample order, and remain distinct. Their old import names are retained. Do not merge the variants without numerical replay. Source and target runners and Khan remain in research/. Stopped graph and robust-margin work is physically separated in archive/. Historical scripts remain until dependency inventory is complete.

Private raw data and private repository files are not copied into this public repository. Earlier response-ml experiments use different endpoints. No manuscript changes or scientific results are implied. Fresh-clone and full data replay remain release gates.

The source shared-shift and external alias runners now record cutoff exactness status; a failed sufficient condition is reported as conservative bounds, not sharp BA. These data-dependent runners have not been freshly replayed.
