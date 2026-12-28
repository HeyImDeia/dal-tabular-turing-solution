"""Multi-scale resolution, periodic heaping and local support mass.

Use repeated step sizes and modular concentrations estimated on real support
to distinguish sampling a discrete empirical distribution from smooth values
rendered at the same nominal precision.
"""

import numpy as np

from .core import pack, summary
from .marginal import grid


def _lattice(r):
    # Estimate the main grid, then refine phase against inliers. Around a
    # broad univariate mode even a handful of off-grid values bias phase.
    conf, step, origin = grid(r)
    if step == 0 or conf < 0.5:
        return 0.0, 0.0, 0.0
    vals = np.unique(r)
    for tolerance in [0.16, 0.04, 0.01, 0.001, 0]:
        k = np.rint((vals - origin) / step)
        ok = np.abs(vals - origin - k * step) <= max(1.1e-6, tolerance * step)
        if ok.sum() < 8:
            break
        a = k[ok]
        v = a - a.mean()
        if v @ v < 1e-9:
            break
        estimate = v @ vals[ok] / (v @ v)
        origin = vals[ok].mean() - estimate * a.mean()
        step = estimate
    rate = np.mean(np.abs((vals - origin) - np.round((vals - origin) / step) * step) < 1e-6)
    if rate < 0.45:
        return 0.0, 0.0, 0.0
    return rate, step, origin


def _mass(r, q):
    v, cnt = np.unique(r, return_counts=True)
    ix = np.searchsorted(v, q).clip(max=len(v) - 1)
    count = np.where(v[ix] == q, cnt[ix], 0)
    d = max(len(v), 1)
    stat = {}
    for w in [6, 32]:
        # Cardinality and expected unseen mass in a moving support window.
        a = (ix - w).clip(min=0)
        b = (ix + w + 1).clip(max=d)
        total = np.r_[0, cnt.cumsum()]
        freq = total[b] - total[a]
        ones = np.r_[0, (cnt == 1).cumsum()]
        p = (ones[b] - ones[a] + 0.5) / (freq + 1)
        stat[f"new{w}"] = (count == 0) - p
        stat[f"surp{w}"] = -np.log(np.where(count > 0, 1 - p, p))
        stat[f"surplus{w}"] = np.log((count + 0.25) * (b - a) / (freq + 0.25))
    return count, stat


def _digits(v, step, origin, n):
    raw = (v - origin) / step
    k = np.rint(raw).astype(np.int64)
    on = np.abs((raw - k) * step) <= 1e-6
    scores = []
    anomalous = []
    supported = []
    for base in (2, 3, 5, 7, 10, 12, 24, 25, 50, 100, 500, 1000):
        rem = k % base
        cnt = np.bincount(rem[:n][on[:n]], minlength=base)
        total = cnt.sum()
        # Smoothed mass at a digit relative to a uniform null.
        observed = cnt[rem[n:]] * on[n:]
        ratio = (observed + 4) / (total / base + 4)
        peak = np.argmax(cnt)
        weight = np.log((cnt[peak] + 4) / (total / base + 4))
        scores.append(np.log(ratio))
        anomalous.append(np.where((rem[n:] == peak) & on[n:], 0, weight))
        supported.append(((rem[n:] == peak) & on[n:]) * weight)
    m = np.stack(scores, 1)
    return dict(
        modmin=m.min(1),
        modmax=m.max(1),
        modmean=m.mean(1),
        heap=np.mean(supported, 0),
        avoid=np.mean(anomalous, 0),
        heaviest=np.max(supported, 0),
        missing=np.max(anomalous, 0),
        off=(~on[n:]).astype(float),
    )


def resolution(x, c, n):
    lists = {}
    m = len(x) - n
    for v in x.T:
        r, q = np.sort(v[:n]), v[n:]
        count, values = _mass(r, q)
        rate, step, origin = _lattice(r)
        if step > 0 and rate > 0.55:
            dig = _digits(v, step, origin, n)
            # Compare the occupancy at this point to a smooth intensity on
            # either side excluding the central bin.
            for span in (4, 24, 128):
                left = np.searchsorted(r, q - (span + 0.25) * step)
                right = np.searchsorted(r, q + (span + 0.25) * step)
                lam = (right - left - count + 0.5) / (2 * span)
                dig[f"empty{span}"] = (count == 0) * np.log1p(lam)
                dig[f"hot{span}"] = np.log((count + 0.5) / (lam + 0.5))
                dig[f"resid{span}"] = (count - lam) / np.sqrt(lam + 0.25)
                dig[f"missing{span}"] = (count == 0) - np.exp(-lam)
            for key, value in dig.items():
                lists.setdefault(key, []).append(value)
        for key, value in values.items():
            lists.setdefault(key, []).append(value)
    out = {}
    names = ["modmin", "modmax", "modmean", "heap", "avoid", "heaviest", "missing", "off"]
    names.extend(key + str(w) for w in (4, 24, 128) for key in ["empty", "hot", "resid", "missing"])
    names.extend(key + str(w) for w in (6, 32) for key in ["new", "surp", "surplus"])
    for key in names:
        mat = np.column_stack(lists.get(key, [np.zeros(m)]))
        summary(out, "res_" + key, mat, True)
    return pack(out)
