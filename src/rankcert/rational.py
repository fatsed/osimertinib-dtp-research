"""Opt-in exact arithmetic for fixed affine rank classifiers.

Inputs are Python int, Fraction or finite float (its exact binary value).
Missing observations are None or float NaN. New ties are allowed; observed
order and ties are preserved. Results are Fraction, never rounded floats.
"""
from fractions import Fraction
from math import isfinite, isnan


def _q(value):
    if type(value) is int or isinstance(value, Fraction):
        return Fraction(value)
    if type(value) is float and isfinite(value):
        return Fraction.from_float(value)
    raise ValueError("expected int, Fraction or finite Python float")


def _blocks(weights, observations):
    w, x = tuple(map(_q, weights)), tuple(observations)
    if not w or len(w) != len(x):
        raise ValueError("nonempty equally sized weights and observations required")
    groups, missing = {}, []
    for t, v in zip(w, x):
        if v is None or (type(v) is float and isnan(v)):
            missing.append(t)
        else:
            key = _q(v)
            a, c = groups.get(key, (0, Fraction(0)))
            groups[key] = a + 1, c + t
    return len(w), [groups[v] for v in sorted(groups)], missing


def _lower(blocks, missing):
    # Density pooling of consecutive observed blocks, then merge singletons.
    stack = []
    for i, (a, c) in enumerate(blocks):
        stack.append((i, i + 1, a, c))
        while len(stack) > 1:
            h, _, p, q = stack[-2]
            j, k, u, v = stack[-1]
            if q * u >= v * p:
                break
            stack[-2:] = [(h, k, p + u, q + v)]
    m = sorted(missing, reverse=True)
    pos = j = 0
    val = Fraction(0)
    for h, k, p, q in stack:
        while j < len(m) and m[j] * p >= q:
            pos += 1
            val += pos * m[j]
            j += 1
        for a, c in blocks[h:k]:
            val += c * (pos + Fraction(a + 1, 2))
            pos += a
    for t in m[j:]:
        pos += 1
        val += pos * t
    return val


def rank_bounds(weights, observations, bias=0):
    """Attained minimum and maximum normalized average-rank affine scores."""
    p, blocks, missing = _blocks(weights, observations)
    bias = _q(bias)
    return (bias + _lower(blocks, missing) / p,
            bias - _lower([(a, -c) for a, c in blocks], [-t for t in missing]) / p)


def half_gap_bound(weights, observations):
    """Upper bound on consecutive attainable weak-order score gaps."""
    p, blocks, missing = _blocks(weights, observations)
    if not missing:
        return Fraction(0)
    lo, hi = min(missing), max(missing)
    d = max([hi - lo] + [abs(a * t - c) for a, c in blocks for t in (lo, hi)])
    return d / (2 * p)


def _interval(pair):
    a, b = map(_q, pair)
    if a > b:
        raise ValueError("interval endpoints out of order")
    return a, b


def balanced_accuracy_bounds(labels, scores, cutoff):
    """Sharp BA on a closed cutoff interval, conditional on independent scores."""
    y, z = tuple(labels), tuple(map(_interval, scores))
    if len(y) != len(z) or any(type(t) is not int or t not in (0, 1) for t in y):
        raise ValueError("matching binary integer labels required")
    p, n = sum(y), len(y) - sum(y)
    if not p or not n:
        raise ValueError("both classes required")
    a, b = _interval(cutoff)
    low = high = p * n
    events = {}
    for t, (l, u) in zip(y, z):
        for v, dl, dh in ((l, -n, 0), (u, 0, -n)) if t else ((u, p, 0), (l, 0, p)):
            ol, oh = events.get(v, (0, 0))
            events[v] = ol + dl, oh + dh
    ordered = sorted(events.items())
    i = 0
    while i < len(ordered) and ordered[i][0] <= a:
        _, (dl, dh) = ordered[i]
        low += dl
        high += dh
        i += 1
    minimum, maximum = low, high
    for v, (dl, dh) in ordered[i:]:
        if v > b:
            break
        low += dl
        high += dh
        minimum, maximum = min(minimum, low), max(maximum, high)
    return Fraction(minimum, 2 * p * n), Fraction(maximum, 2 * p * n)


def certify_cohort(weights, bias, references, source_envelope, specimens, labels):
    """Exact arithmetic; outer_only results are conservative, not sharp.

    Assumes one common cutoff, attainable score endpoints, independent
    completions and a valid source envelope. No statistical coverage claim.
    """
    w, ref, x, y = tuple(weights), tuple(map(tuple, references)), tuple(map(tuple, specimens)), tuple(labels)
    a, b = _interval(source_envelope)
    if not ref or len(x) != len(y) or any(type(t) is not int or t not in (0, 1) for t in y) or set(y) != {0, 1}:
        raise ValueError("references and both binary classes required")
    rb = [rank_bounds(w, r, bias) for r in ref]
    gaps = [half_gap_bound(w, r) for r in ref]
    z = [rank_bounds(w, r, bias) for r in x]
    cut = max(l - b for l, _ in rb), min(u - a for _, u in rb)
    status = "infeasible" if cut[0] > cut[1] else "exact" if all(g <= b - a for g in gaps) else "outer_only"
    result = dict(status=status, cutoff=cut, reference_bounds=rb, half_gap_bounds=gaps,
                  specimen_bounds=z, ba_bounds=None, decisions=None)
    if status != "infeasible":
        result["ba_bounds"] = balanced_accuracy_bounds(y, z, cut)
        result["decisions"] = [1 if l > cut[1] else -1 if u <= cut[0] else 0 for l, u in z]
    return result
