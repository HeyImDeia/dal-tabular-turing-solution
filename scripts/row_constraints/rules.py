"""Detection-only evidence from the numerical structure of real training rows.

All fitted quantities use split.ref. No generator labels, row IDs, or query
distribution are used in computing a rule. The schemas and constants below
were identified on this competition. See README for selection caveats.
"""
from functools import lru_cache

import numpy as np
from scipy.special import gammaln

from src.features.lattice import estimate

# Origins in displayed units from training references. Keep origins fixed
# across robustness checks even when a new subsample lacks the minimum.
ORIGINS = {
    3: {5: -0.899677, 10: -1.005804},
    6: {5: -0.730934, 9: -0.987627},
    13: {8: -0.988198},
    16: {8: -0.974155, 11: -0.855157},
    21: {3: -1.027893, 12: -2.381025},
    22: {6: -2.248114},
    23: {4: -0.790308, 10: -0.742654},
    26: {4: -0.833181, 7: -0.505967, 12: -1.027107},
    31: {1: -0.811631, 10: -1.030153},
    36: {1: -0.765990, 10: -0.829684},
}
# Time fractions with a whole-second resolution, then rounded to 5 or 6 decimals.
CLOCKS = {3: {5: 100000, 10: 1000000}, 13: {8: 100000}, 16: {8: 1000000, 11: 100000}}
# Binary category with a discrete component, count/total column, SD column, scale.
GAPS = {6: (7, "L299", 9, 5, 100), 23: (6, "L136", 4, 10, 1000),
        36: (5, "L409", 10, 1, 100)}


def units(t, ref):
    columns = {}
    for c, origin in ORIGINS[t.index].items():
        x = t.x[f"f{c:02d}"].to_numpy()
        grid = estimate(x[ref])
        if grid.support < .95:
            raise ValueError(f"Unreliable measurement {t.name} {c} {grid}")
        decoded, _ = grid.decode(np.r_[origin, x])
        columns[c] = decoded[1:] - decoded[0]
    return columns


def invalid_time(v, scale, ref):
    # The unknown translation places the legal residues on a circular arc
    # of width 86400/scale seconds. Infer its midpoint from the largest gap.
    phases = (v * 86400 % scale) / scale
    z = np.sort(phases[ref])
    gaps = np.diff(np.r_[z, z[0] + 1])
    i = gaps.argmax()
    midpoint = (z[i] + gaps[i] / 2 + .5) % 1
    distance = abs((phases - midpoint + .5) % 1 - .5)
    return distance > 43200 / scale + .0001


def invalid_mean(value, count, zero, scale):
    z = (value - zero) * count / scale
    return (count <= 0) | (abs(z - np.rint(z)) * scale > 1.2 * count)


def invalid_moments(u, v, w):
    """T26. Search for jointly feasible integer moments, allowing rounding.

    S, Q, T, R denote sums of first through fourth powers. Given n and
    the mean, infer S. The sample SD fixes Q to within a rounding interval.
    Use T = S mod 6 and R = Q mod 12 to test the unbiased excess kurtosis.
    """
    scale = 501021.6
    counts = np.arange(6, 301)
    total = np.rint((u[:, None] / scale - 5 / 6) * counts)
    error = u[:, None] - (total / counts + 5 / 6) * scale
    i, j = np.nonzero(abs(error) <= 1.1)
    n, s = counts[j], total[i, j]
    q = (v[i] * 10 / scale) ** 2 * (n - 1) + s**2 / n
    q = 2 * np.rint((q - s) / 2) + s
    var = np.maximum((q - s**2 / n) / (n - 1), 0)
    valid = (abs(np.sqrt(var) * scale / 10 - v[i]) <= 1.1) & (q >= abs(s))
    valid &= q >= s**2 / n - 1e-8
    k = w[i] / 10000 - 10 / 3
    factor = (n - 1) * (n - 2) * (n - 3) / (n * (n + 1)) * var**2
    m4 = (k + 3 * (n - 1)**2 / ((n - 2) * (n - 3))) * factor
    # After expanding the fourth central moment the unobserved part
    # is 12*a - 24*S*b/n for integers a, b.
    residue = m4 - 6 * (s / n)**2 * q + 3 * s**4 / n**3 + 4 * s**2 / n - q
    step = 12 * np.gcd((2 * s).astype(int), n) / n
    valid &= abs(residue - step * np.rint(residue / step)) <= .00011 * factor + 1e-7
    valid &= (k <= n + .0001) & (k >= -2 * (n - 1) / (n - 3) - .0001)
    valid &= (v[i] != 0) | (w[i] == 33333)
    bad = np.ones(len(u), bool)
    bad[i[valid]] = False
    return bad


def hard_rules(t, ref, x):
    i = t.index
    if i in CLOCKS:
        return np.logical_or.reduce([invalid_time(x[c], scale, ref) for c, scale in CLOCKS[i].items()])
    if i == 21:
        return invalid_mean(x[12], x[3] + 8, 357872, 501021.6)
    if i == 31:
        return invalid_mean(x[1], x[10] + 7, 38968, 50102.16)
    if i == 26:
        return invalid_moments(x[4], x[7], x[12])
    if i == 22:
        y = t.x.f07.to_numpy() * 1e6
        return (y > 0) & (abs(y - .25567 * x[6] - 481748.03) > .65)
    raise ValueError(i)


@lru_cache(maxsize=1)
def gap_distributions():
    """A probability model for discrete sample SDs, including zero padding.

    For k positive integers of total S, count ordered compositions by sum
    of squares using a recurrence. Within each k, S give equal probability
    to each composition. Discount additional zeros geometrically. These are
    statistical assumptions, so this is only used as soft evidence.
    """
    limit = 51
    probs = {i: np.zeros((limit + 1, 37 * sc + 1)) for i, (*_, sc) in GAPS.items()}
    field = np.zeros((limit + 1, limit**2 + 1))
    field[0, 0] = 1
    for k in range(1, limit + 1):
        nxt = np.zeros_like(field)
        for h in range(1, limit - k + 2):
            nxt[h:, h*h:] += field[:-h, :-h*h]
        field = nxt
        s, sq = np.nonzero(field)
        mass = field[s, sq] * np.exp(gammaln(k) + gammaln(s - k + 1) - gammaln(s)) / np.sqrt(k)
        for n in range(max(2, k), min(k + 25, limit + 1)):
            sd = np.sqrt(np.maximum((sq - s**2 / n) / (n - 1), 0))
            weight = mass * np.exp(-.65 * (n - k))
            for i, view in probs.items():
                idx = np.rint(sd * GAPS[i][-1]).astype(int)
                if i == 6:
                    np.add.at(view, (s, idx), weight * np.exp(-.25 * k))
                else:
                    view[k] += np.bincount(idx, weights=weight, minlength=view.shape[1])
    for view in probs.values():
        view /= view.sum(1, keepdims=True).clip(1e-40)
    return probs


def gap_evidence(t, ref, x):
    cat, level, count, measure, scale = GAPS[t.index]
    group = t.x[f"f{cat:02d}"].to_numpy() == level
    h, sd = x[count], x[measure]
    eligible = group & (h > 0)
    if t.index == 6:
        eligible &= h % 100 == 0
        h = h // 100
    p = gap_distributions()[t.index]
    h = h.clip(0, len(p) - 1)
    sel = ref[group[ref]]
    marginal = np.bincount(h[sel], minlength=len(p)) @ p / len(sel)
    z = sd.clip(0, p.shape[1] - 1)
    observed = p[h, z]
    smooth = np.exp(-sd / scale / 6) / (6 * scale)
    evidence = np.zeros(len(h))
    for other in [smooth, marginal[z] + .03 * smooth]:
        evidence += .25 * np.log((other + .01 * observed) / (observed + .01 * other))
    return np.where(eligible, evidence, 0.)

