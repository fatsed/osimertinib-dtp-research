"""Research-only exact BA extrema over a canonical closed cutoff union.

All scores and cutoffs use the same units. Inputs must be int or Fraction;
no implicit floating-point conversion. Prediction is positive iff s > t.
Reference and evaluation completions are independent. Empty cutoff union
returns None (no feasible evaluation), not a numerical BA bound.
"""
from fractions import Fraction


def _rational(x):
    return type(x) is int or isinstance(x, Fraction)


def disconnected_ba_bounds(labels, score_bounds, cutoffs):
    """Return ((min BA, max BA), (min witness, max witness)) or None."""
    labels, score_bounds, cutoffs = tuple(labels), tuple(score_bounds), tuple(cutoffs)
    if (len(labels) != len(score_bounds) or
            any(type(y) is not int or y not in (0, 1) for y in labels) or
            not 0 < sum(labels) < len(labels)):
        raise ValueError('both binary classes and matching score bounds required')
    for intervals in (score_bounds, cutoffs):
        for lo, hi in intervals:
            if not _rational(lo) or not _rational(hi) or lo > hi:
                raise ValueError('ordered exact rational endpoints required')
    if any(left[1] >= right[0] for left, right in zip(cutoffs, cutoffs[1:])):
        raise ValueError('cutoffs must be canonical sorted disjoint closed intervals')
    if not cutoffs:
        return None
    p, n = sum(labels), len(labels) - sum(labels)
    # At minus infinity every prediction is positive, hence BA = 1/2.
    low = high = p * n
    events = {}
    for y, (lo, hi) in zip(labels, score_bounds):
        for t, dl, dh in ((lo, -n, 0), (hi, 0, -n)) if y else ((hi, p, 0), (lo, 0, p)):
            old_l, old_h = events.get(t, (0, 0))
            events[t] = old_l + dl, old_h + dh
    ordered = sorted(events.items())
    i = 0
    best_low = best_high = None
    min_t = max_t = None
    for a, b in cutoffs:
        # Events in gaps still change the state, but are never candidates.
        while i < len(ordered) and ordered[i][0] <= a:
            _, (dl, dh) = ordered[i]
            low += dl; high += dh; i += 1
        if best_low is None or low < best_low:
            best_low, min_t = low, a
        if best_high is None or high > best_high:
            best_high, max_t = high, a
        while i < len(ordered) and ordered[i][0] <= b:
            t, (dl, dh) = ordered[i]
            low += dl; high += dh; i += 1
            if low < best_low:
                best_low, min_t = low, t
            if high > best_high:
                best_high, max_t = high, t
    den = 2 * p * n
    return (Fraction(best_low, den), Fraction(best_high, den)), (min_t, max_t)
