"""Release-facing workflow with explicit threshold exactness status."""
import numpy as np
from .rank_completion import bounds
from .classical import gap_bound
from .shared_threshold import checked_cutoff_interval, ba_bounds, calls


def certify_cohort(weights, bias, references, source_envelope, specimens, labels):
    """Return conditional empirical BA bounds and conservative decisions.

    Missing expression is NaN. Labels must contain both classes (0, 1).
    All rows share one fixed affine classifier. Independent completions
    and the source envelope are assumptions, not established transport facts.
    """
    w = np.asarray(weights, dtype=float)
    ref = np.asarray(references, dtype=float)
    x = np.asarray(specimens, dtype=float)
    y = np.asarray(labels)
    if w.ndim != 1 or not w.size or not np.isfinite(w).all() or not np.isfinite(bias):
        raise ValueError("invalid affine classifier")
    if any(a.ndim != 2 or a.shape[1] != w.size or not len(a) or np.isinf(a).any()
           for a in (ref, x)):
        raise ValueError("invalid reference or specimen matrix")
    if y.shape != (len(x),) or not np.isin(y, [0, 1]).all() or len(np.unique(y)) != 2:
        raise ValueError("labels must contain both binary classes (0, 1)")
    ref_bounds = [bounds(w, row, bias) for row in ref]
    gaps = [gap_bound(w, row) for row in ref]
    cut, status = checked_cutoff_interval(ref_bounds, source_envelope, gaps)
    result = {"cutoff": cut, "status": status, "reference_bounds": ref_bounds,
              "gap_bounds": gaps, "ba_bounds": None, "independent_ba_bounds": None,
              "decisions": None}
    if status == "infeasible":
        return result
    z = [bounds(w, row, bias) for row in x]
    shared, independent = ba_bounds(y, z, cut)
    result.update(ba_bounds=shared, independent_ba_bounds=independent,
                  decisions=calls(z, cut).tolist(), specimen_bounds=z)
    # For outer_only, BA bounds are conservative, not necessarily sharp.
    return result
