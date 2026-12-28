"""Univariate support, exact matching, marginal spacing and mixture frequencies."""

import numpy as np

from .core import normal, pack, ranks, standardize, summary


def grid(x):
    """Robust fit of the dominant coarse grid in a rounded standardized column.

    Consecutive gaps near the modal positive spacing refine its period. A
    circular mean recovers the phase without needing an absolute origin.
    Only accept a grid if the phase concentration is high on unique values.
    """
    vals = np.unique(np.rint(x * 1e6).astype(np.int64))
    diffs = np.diff(vals)
    gaps, count = np.unique(diffs, return_counts=True)
    if not len(gaps):
        return 0, 0, 0
    valid = gaps >= 5
    if not valid.any():
        return 0, 0, 0
    # Also allow a period whose one-unit differences round in both directions.
    mode = gaps[valid][np.argmax(count[valid])]
    if (abs(diffs - mode) <= 1).mean() < 0.016:
        return 0, 0, 0
    best = (0, 0, 0)
    for div in (1, 2, 3, 4, 5, 10):
        d = np.mean(diffs[abs(diffs - mode) <= 1]) / div
        if d < 3:
            continue
        for k in (3, 12, 80, 500, 5000):
            m = np.rint(diffs / d)
            take = (m > 0) & (m <= k * div) & (np.abs(diffs - d * m) <= 1.2)
            if take.any():
                d = (m[take] @ diffs[take]) / (m[take] @ m[take])
        # Refine the phase on successively larger windows around the median.
        center = np.median(vals)
        s = vals - center
        for size in (128, 1024, 8192, 1e8):
            win = s[np.abs(s) < size * d]
            if len(win) < 10:
                continue
            mean = np.exp(2j * np.pi * win / d).mean()
            phase = np.angle(mean) / (2 * np.pi)
            m = np.rint(win / d - phase)
            ok = np.abs(win / d - phase - m) < min(0.25, 1.2 / d + 0.02)
            if ok.sum() > 6 and m[ok].std() > 0:
                v = m[ok] - m[ok].mean()
                d = v @ win[ok] / (v @ v)
        if d < 3:
            continue
        mean = np.exp(2j * np.pi * s / d).mean()
        conf = abs(mean)
        if conf > best[0]:
            best = (conf, d * 1e-6, center * 1e-6 + np.angle(mean) / (2 * np.pi) * d * 1e-6)
        if conf > 0.9:
            break
    return best


def _freq(x, n):
    _, a = np.unique(x, return_inverse=True)
    u = np.bincount(a[:n], minlength=a.max() + 1)[a[n:]]
    v = np.bincount(a[n:], minlength=a.max() + 1)[a[n:]] - 1
    return u, v


def marginal(x, c, n):
    out = {}
    r = x[:n]
    a = x[n:]
    m = len(a)
    u = ranks(x, n)[n:]
    z = standardize(x, n)[n:]
    lo, hi = r.min(0), r.max(0)
    summary(out, "tail_abs", abs(z), True)
    summary(out, "tail_gauss", abs(normal(u)), True)
    summary(out, "tail_norm", normal(u) ** 2)
    summary(out, "tail_depth", abs(u - 0.5), True)
    summary(out, "tail_center", np.abs(z) < 0.15)
    summary(out, "tail_rare", (u < 0.01) | (u > 0.99))
    summary(out, "tail_range", np.abs((a - lo) / (hi - lo).clip(1e-8) - 0.5), True)
    for label, v in [
        ("excess", (a > hi) | (a < lo)),
        ("edge", (a == hi) | (a == lo)),
        ("end", (a >= hi) | (a <= lo)),
        ("near", (u < 0.003) | (u > 0.997)),
    ]:
        out["tail_" + label] = v.mean(1)
        out["tail_" + label + "_n"] = v.sum(1)
    # Precision of the displayed standardized values. Digits alone can be noise.
    micro = np.rint(a * 1e6).astype(np.int64)
    for base in (10, 100, 1000, 1000000):
        out["decimal_" + str(base)] = (micro % base == 0).mean(1)
    cols = {}
    for j, b in enumerate(a.T):
        vals = np.sort(r[:, j])
        i = np.searchsorted(vals, b)
        left = abs(b - vals[np.maximum(0, i - 1)])
        right = abs(b - vals[np.minimum(n - 1, i)])
        dist = np.minimum(left, right)
        fr, fm = _freq(x[:, j], n)
        values, cnt = np.unique(vals, return_counts=True)
        # Singleton fraction estimates the missing mass of a fresh sample.
        miss = (cnt == 1).sum() / n
        hit = fr > 0
        diffuse = fr < 2
        ratio = np.log((fm + 0.5) / (fr + 0.5) * n / m)
        gap = np.log1p(dist * 1e6)
        v = {
            "seen": hit,
            "unexpected": hit - 1.0 + miss,
            "miss": diffuse,
            "support": np.log1p(fr),
            "novel": ~hit & (fm > 0),
            "mixrep": np.log1p(fm),
            "excess": ratio,
            "excesspos": np.maximum(0, ratio),
            "unique": ~hit & (fm == 0),
            "gap": gap,
            "near": dist / (left + right + 1e-8),
            "repeated": hit & (fr <= 2),
            "concentrated": (fr == 0) * np.log1p(fm),
            "novel_multi": ~hit & (fm >= 2),
            "rarity": (1 - hit.astype(float)) * (1 - miss),
            "surprise": -np.log(np.where(hit, 1 - miss, miss) + 0.005),
        }
        for k in (3, 20):
            width = vals[(i + k).clip(max=n - 1)] - vals[(i - k).clip(min=0)]
            v[f"knn{k}"] = np.log1p(width * 1e6)
            v[f"gap{k}"] = np.log1p(dist * (2 * k) / (width + 1e-6))
            v[f"spread{k}"] = np.log1p((left + right) * (2 * k) / (width + 1e-6)) * (~hit)
            # Test density in adaptive neighbourhoods fixed by reference order.
            mix = np.sort(b)
            target = np.searchsorted(mix, vals[(i + k).clip(max=n - 1)], "right") - np.searchsorted(
                mix, vals[(i - k).clip(min=0)]
            )
            denom = np.searchsorted(vals, vals[(i + k).clip(max=n - 1)], "right") - np.searchsorted(
                vals, vals[(i - k).clip(min=0)]
            )
            v[f"density{k}"] = np.log((np.maximum(0, target - 1) + 1) / (denom * m / n + 1))
        conf, step, origin = grid(vals)
        if conf >= 0.7:
            e = abs((b - origin) / step - np.rint((b - origin) / step))
        else:
            e = np.zeros(m)
        v["grid"] = e
        v["offgrid"] = e * step > 1.1e-6
        v["residue"] = np.maximum(e * step * 1e6 - 0.6, 0)
        v["micro"] = np.minimum(e * step * 1e6, 0.51)
        for key, value in v.items():
            cols.setdefault(key, []).append(value)
    for key, items in cols.items():
        mat = np.stack(items, 1).astype(float)
        summary(
            out,
            "mg_" + key,
            mat,
            key in {"gap", "gap20", "density20", "support", "excess", "mixrep"},
        )
        if key in {"seen", "offgrid", "unique", "novel", "novel_multi"}:
            out["mg_" + key + "_min"] = mat.min(1)
    fr, fm = np.asarray([_freq(v, n) for v in c.T]).transpose(1, 2, 0)
    summary(out, "cat_surprise", -np.log((fr + 0.5) / n), True)
    summary(out, "cat_ratio", np.log((fm + 2) / (fr * m / n + 2)), True)
    summary(out, "cat_freq", fr / n, True)
    return pack(out)
