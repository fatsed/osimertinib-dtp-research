# Code organization

Canonical code: src/rankcert/rank_completion.py (hull), reference.py (DP and box), classical.py (chain and gap), shared_threshold.py (event sweep), api.py (validated workflow). Original imports remain compatibility entry points. Floating-point arithmetic, not a formally verified solver.

Historical source model recipes in research/base_study and research/rank_completion/evaluate.py differ in arithmetic and sample order. Do not merge them without numerical replay. Source and target runners and Khan remain in research/. Stopped graph and robust-margin work is physically separated in archive/. Historical scripts remain until dependency inventory is complete.

Private raw data and private repository files are not copied into this public repository. Earlier response-ml experiments use different endpoints. No manuscript changes or scientific results are implied. Fresh-clone and full data replay remain release gates.
