"""Exact relationships that hold on every reference and calibration real. Returns the query rows that break one."""
import numpy as np
import pandas as pd

from src.features.lattice import estimate
from src.structure import rate_ok

VARIANCE = {
    22: ("f09", "f10", 10000, 8660, [("f05", 100000), ("f08", 100000)]),
    24: ("f06", "f04", 1000, 866, [("f01", 10000), ("f14", 10000), ("f05", 100000)]),
}


def variance_bound(U, ti):
    """No set of distinct ranks of the implied size can give the displayed standard deviation."""
    nc, vc, sc, off, rates = VARIANCE[ti]
    n, v = U[nc] + 8, U[vc]
    bad = np.zeros(len(n), bool)
    for a in range(0, len(n), 500):
        ns, vs = n[a : a + 500, None], v[a : a + 500, None]
        m = np.arange(2, max(int(ns.max()), 3) + 1)[None, :]
        ok = m <= ns
        for c, s in rates:
            ok = ok & rate_ok(U[c][a : a + 500, None], m, s)
        lo, hi = [((vs + off + e) / sc) ** 2 * m * m * (m - 1) for e in (-0.51, 0.51)]
        mn = m * m * (m * m - 1) / 12.0
        mx = mn + (m // 2) * ((m + 1) // 2) * (ns - m) * ns
        bad[a : a + 500] = ~(ok & (np.ceil(lo) <= np.floor(hi)) & (hi >= mn) & (lo <= mx)).any(1)
    return bad


def broken(t, s):
    rc, n = np.r_[s.ref, s.cal], len(t.x)
    out = np.zeros(n, bool)
    U, step = {}, {}
    for c in t.num:
        x = t.x[c].to_numpy(float)
        g = estimate(x[s.ref])
        if g.support >= 0.99:
            d, _ = g.decode(x)
            U[c], step[c] = d - d[s.ref].min(), g.step
    whole = []
    if t.index in VARIANCE:
        whole.append(variance_bound(U, t.index))
    if t.index == 6:  # two-observation groups: sd <= range / sqrt(2)
        whole.append((t.x["f07"].to_numpy() != "L299") & (U["f05"] > (U["f09"] + 0.5) / np.sqrt(2.0) + 0.51))
    for bad in whole:
        if not bad[rc].any():
            out |= bad
    cats = t.x[list(t.cat)].astype(str)
    R, C, B = cats.iloc[s.ref], cats.iloc[s.cal], cats.iloc[rc]
    for a in cats:
        for b in cats:
            if a == b or not (R.groupby(a)[b].nunique() == 1).all():
                continue
            if R[b].nunique() < 2 or (R[a].value_counts() >= 20).sum() < 2:
                continue
            p = C[a].map(R.groupby(a)[b].first())
            if (p.isna() | (p == C[b])).all() and (B.groupby(a)[b].nunique() == 1).all():
                k = B[a].value_counts()
                p = cats[a].map(B.groupby(a)[b].first()[k[k >= 15].index])
                out |= p.notna().to_numpy() & (p.to_numpy() != cats[b].to_numpy())
    for a in U:
        top = pd.Series(U[a][s.ref]).value_counts().head(2)
        for b in U:
            if a == b:
                continue
            if 0.85 <= step[a] / step[b] <= 1.18:
                d, e = (U[a] - U[b])[s.ref], (U[a] - U[b])[s.cal]
                hit = (d >= d.max() - 1).sum()
                tight = np.ptp(d) >= 20 and hit >= 15 and e.max() <= d.max()
                if tight and np.corrcoef(U[a][s.ref], U[b][s.ref])[0, 1] > 0.5:
                    if (e >= d.max() - 2).sum() >= 2 or hit >= 50:
                        out |= U[a] - U[b] > d.max()
            for v, k in top.items():
                mr, mc = U[a][s.ref] == v, U[a][s.cal] == v
                if k < max(40, int(0.03 * len(s.ref))) or mc.sum() < 5:
                    continue
                r, c = U[b][s.ref], U[b][s.cal]
                if np.ptp(r[mr]) == 0 and np.ptp(c[mc]) == 0 and np.ptp(r) > 0 and r[mr][0] == c[mc][0]:
                    out |= (U[a] == v) & (U[b] != r[mr][0])
    if out[rc].any():
        raise ValueError(f"A training real breaks a law on {t.name}")
    return out[s.query]
