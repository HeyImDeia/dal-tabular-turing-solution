"""Joint rounding constraints for estimates computed on the same integer sample."""

import numpy as np

from .structure import ROOT_PAIRS, Measurements, root_error


def sample_support(se, sd, scale, skew=None, kurtosis=None, max_n=120):
    """Check standard error, standard deviation and optional adjusted moments.

    We can translate all integer observations by the same integer without
    changing central moments. Thus it suffices to consider sums S in [0, n).
    For a sum of squares Q, the integer H = n Q - S**2 must be consistent
    with both rounded measurements. Additional congruences for sums of
    third and fourth powers follow from x**3 = x mod 6 and the fact that
    the product of four consecutive integers is divisible by 24.

    The zero-variance case uses the observed convention of zero skewness
    and zero excess kurtosis. Scales of the optional inputs are 1e5 and
    scale respectively. A true result is a necessary condition only.
    """
    se, sd = (np.asarray(v, dtype=float) for v in (se, sd))
    ok = (se == 0) & (sd == 0)
    if skew is not None:
        ok &= skew == 0
    if kurtosis is not None:
        ok &= kurtosis == 0
    # Enumerate counts in the supported range because the rounded ratio
    # can be off by more than one at small standard errors.
    tol = 0.5000001
    for n in range(6, max_n + 1):
        idx = np.flatnonzero(
            (~ok) & (se >= 0) & (sd > 0) & (np.abs(sd - np.sqrt(n) * se) <= tol * (1 + np.sqrt(n)))
        )
        if not len(idx):
            continue
        lo = np.maximum((sd[idx] - tol), (se[idx] - tol) * np.sqrt(n))
        hi = np.minimum((sd[idx] + tol), (se[idx] + tol) * np.sqrt(n))
        h0 = np.ceil(n * (n - 1) * (lo / scale) ** 2).astype(np.int64)
        h1 = np.floor(n * (n - 1) * (hi / scale) ** 2).astype(np.int64)
        for j in range(int(max(0, (h1 - h0).max() + 1))):
            keep = (h0 + j <= h1) & ~ok[idx]
            if not keep.any():
                continue
            ids = idx[keep]
            h = (h0[keep] + j)[:, None]
            sums = np.arange(n)
            q, rem = np.divmod(h + sums**2, n)
            i, s = np.nonzero((rem == 0) & ((q - sums) % 2 == 0))
            if not len(i):
                continue
            rows = ids[i]
            sd_exact = np.sqrt(h[i, 0] / n / (n - 1))
            sq = q[i, s]
            allow = np.ones(len(rows), bool)
            if skew is not None:
                unit = sd_exact**3 * (n - 1) * (n - 2) / n
                center = skew[rows] * unit / 1e5 + 3 * s * sq / n - 2 * s**3 / n**2
                cube = 6 * np.rint((center - s) / 6) + s
                allow &= np.abs(center - cube) <= tol * unit / 1e5
            if kurtosis is not None:
                unit = sd_exact**4 * (n - 1) * (n - 2) * (n - 3) / (n * (n + 1))
                target = kurtosis[rows] / scale + 3.0 * (n - 1) ** 2 / ((n - 2) * (n - 3))
                value = target * unit - 6.0 * s**2 * sq / n**2 + 3.0 * s**4 / n**3
                if skew is None:
                    # Eliminate unknown sum of cubes from the two congruences.
                    value = value * n + (4 * s - 6 * n) * s + 11 * sq * n - 6 * s * n
                    step = np.gcd(24 * n, 6 * (4 * s - 6 * n))
                    err = np.abs(value - step * np.rint(value / step)) / n
                else:
                    value += 4.0 * s * cube / n - (6 * cube - 11 * sq + 6 * s)
                    err = np.abs(value - 24 * np.rint(value / 24))
                allow &= err <= tol * unit / scale + 1e-9
            ok[rows[allow]] = True
    return ok


def extra_moments(table, ref):
    if table.name not in ROOT_PAIRS:
        return np.zeros(len(table.y), bool)
    a = Measurements(table, ref)
    x, z = ROOT_PAIRS[table.name]
    se, sd = a[x], a[z]
    scale = 1000 if table.name == "T13" else 10000
    skew = a[6] - 282843 if table.name == "T16" else None
    kurtosis = None
    if table.name == "T13":
        kurtosis = a[5] - 3333
    elif table.name == "T16":
        kurtosis = a[1] - 33333
    possible = sample_support(se, sd, scale, skew=skew, kurtosis=kurtosis)
    # The fourth numeric field vanishes to a common baseline in constant samples.
    col = {"T03": "f04", "T13": "f02", "T16": "f09"}[table.name]
    values = table.x[col]
    zeros = ref[sd[ref] == 0]
    if len(zeros) >= 20 and values.iloc[zeros].nunique() == 1:
        possible &= (sd != 0) | (values.to_numpy() == values.iloc[zeros[0]])
    return ~possible & (root_error(se, sd) <= 0.50001)
