"""Research-only exact union DP. Integer weights and scaled cutoff endpoints.

Scores are represented by N = sum_j w_j * (2 * average_rank_j).
A source interval [a,b] is supplied in the same numerator units (2*p times
score for integer weights, zero bias). Returned closed intervals are exact
in these units. For rational weights, use a common denominator first.
Missing values are None; observed values are finite ordered integers.
No production API or biological validation claim.
"""


def merge(intervals):
    out = []
    for lo, hi in sorted(intervals):
        if out and lo <= out[-1][1]:
            out[-1] = (out[-1][0], max(hi, out[-1][1]))
        else:
            out.append((lo, hi))
    return tuple(out)


def intersect(left, right):
    """Intersect canonical sorted unions of closed intervals."""
    i = j = 0
    out = []
    while i < len(left) and j < len(right):
        a, b = left[i]
        c, d = right[j]
        if max(a, c) <= min(b, d):
            out.append((max(a, c), min(b, d)))
        if b <= d:
            i += 1
        else:
            j += 1
    return tuple(out)


def feasible_union(w, x, a, b):
    """Return canonical exact offset union; no complete weak-order enumeration."""
    if (not w or len(w) != len(x) or any(type(t) is not int for t in w)
            or any(t is not None and type(t) is not int for t in x)
            or type(a) is not int or type(b) is not int or a > b):
        raise ValueError('expected integer weights, ordered integer observations or None, a <= b')
    observed = {}
    missing = []
    for weight, value in zip(w, x):
        if value is None:
            missing.append(weight)
        else:
            size, total = observed.get(value, (0, 0))
            observed[value] = (size + 1, total + weight)
    blocks = [observed[v] for v in sorted(observed)]
    prefix = [0]
    for size, _ in blocks:
        prefix.append(prefix[-1] + size)
    m = len(missing)
    full = (1 << m) - 1
    counts = [0] * (full + 1)
    sums = [0] * (full + 1)
    for mask in range(1, full + 1):
        bit = mask & -mask
        counts[mask] = counts[mask ^ bit] + 1
        sums[mask] = sums[mask ^ bit] + missing[bit.bit_length() - 1]
    following = None
    for i in range(len(blocks), -1, -1):
        row = [None] * (full + 1)
        for mask in range(full, -1, -1):
            if i == len(blocks) and mask == full:
                row[mask] = ((-b, -a),)
                continue
            pos = prefix[i] + counts[mask]
            free = full ^ mask
            subset = free
            candidates = []
            while True:
                size, total = counts[subset], sums[subset]
                target = mask | subset
                if subset:
                    delta = (2 * pos + size + 1) * total
                    candidates.extend((lo + delta, hi + delta) for lo, hi in row[target])
                if following is not None:
                    length, weight = blocks[i]
                    delta = (2 * pos + length + size + 1) * (weight + total)
                    candidates.extend((lo + delta, hi + delta) for lo, hi in following[target])
                if subset == 0:
                    break
                subset = (subset - 1) & free
            row[mask] = merge(candidates)
        following = row
    return following[0]
