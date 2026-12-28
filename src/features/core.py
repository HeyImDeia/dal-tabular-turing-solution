"""All feature extractors see only real support and an anonymous mixture.

No query labels, split membership, row IDs, or table names enter a feature.
The first n rows of every matrix form the real support.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata


def matrices(t, s):
    idx = np.r_[s.ref, s.cal, s.query]
    a = t.x[t.num].to_numpy()[idx]
    c = np.column_stack([pd.factorize(t.x[f], sort=True)[0][idx] for f in t.cat])
    return a, c, len(s.ref)


def ranks(x, n):
    """Midpoint CDF w.r.t. the fitting reference including a tail correction."""
    r = np.sort(x[:n], axis=0)
    return np.stack(
        [
            (np.searchsorted(b, a, "left") + np.searchsorted(b, a, "right") + 1) / (2 * (n + 1))
            for a, b in zip(x.T, r.T)
        ],
        1,
    )


def normal(x):
    return ndtri(np.clip(x, 1e-6, 1 - 1e-6))


def standardize(x, n):
    return (x - x[:n].mean(0)) / x[:n].std(0).clip(1e-8)


def summary(out, key, m, full=False):
    m = np.asarray(m)
    if m.ndim == 1:
        out[key] = m
        return
    out[key + "_mean"] = np.mean(m, 1)
    out[key + "_max"] = m.max(1)
    if full:
        out[key + "_min"] = m.min(1)
        out[key + "_std"] = m.std(1)
        out[key + "_median"] = np.median(m, 1)


def relative(frame, n_cal, mode="real"):
    """Compare all query features to independent real controls or full mixture.

    Mid-ranks for ties and coarse output precision limit table-size effects.
    """
    a = frame.to_numpy()
    if mode == "raw":
        z = a
    elif mode == "real":
        z = np.round(ranks(a, n_cal), 3)
    elif mode == "mix":
        z = np.round((rankdata(a, method="average", axis=0) - 0.5) / len(a), 3)
    elif mode == "z":
        q = np.quantile(a[:n_cal], [0.05, 0.5, 0.95], axis=0)
        scale = np.maximum((q[2] - q[0]) / 3, 0.1 * a[:n_cal].std(0))
        z = np.arcsinh((a - q[1]) / scale.clip(1e-8)).clip(-6, 6)
    else:
        raise ValueError(mode)
    return pd.DataFrame(z[n_cal:].astype(np.float32), columns=frame.columns)


def pack(out):
    x = pd.DataFrame(out, dtype=np.float32)
    if not np.isfinite(x.values).all():
        raise ValueError(f"Nonfinite columns: {x.columns[~np.isfinite(x.values).all(0)].to_list()}")
    return x
