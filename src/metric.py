"""Table-generator ROC AUC, following Kaggle's published Evaluation section.

For incomplete local labels, report both a common-pair score and separate
component estimates over all defined cells. Never impute an undefined AUC.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata


def auc(pos, neg):
    """Mann-Whitney U with average ranks (half credit for ties)."""
    m, n = len(pos), len(neg)
    if not m or not n:
        return np.nan
    ranks = rankdata(np.concatenate([pos, neg]), method="average")
    return float((ranks[:m].sum() - m * (m + 1) / 2) / (m * n))


def pairs(table, y, score):
    table, y, score = np.asarray(table), np.asarray(y), np.asarray(score)
    if y.ndim != 1 or y.shape != table.shape or score.shape != (len(y), 10):
        raise ValueError("Supply one table, integer label and ten scores per row")
    if not np.isin(y, np.arange(10)).all() or not np.isfinite(score).all():
        raise ValueError("Expected known labels and finite predictions")
    rows = []
    for t in np.unique(table):
        mask = table == t
        a, p = y[mask], score[mask]
        for g in range(1, 10):
            pos = a == g
            if not pos.any():
                continue
            real, other = a == 0, (a > 0) & ~pos
            d = auc(p[pos, 0], p[real, 0])
            s = auc(p[pos, g], p[other, g])
            rows.append(
                (t, g, int(pos.sum()), int(real.sum()), int(other.sum()), d, s, (d + s) / 2)
            )
    return pd.DataFrame(
        rows,
        columns=[
            "table",
            "g",
            "n_pos",
            "n_real",
            "n_other",
            "detection",
            "attribution",
            "combined",
        ],
    )


def summarize(frame):
    """The official-style combined mean requires comparable pairs.

    Also report a wider *proxy* combining all available detection cells with
    all available attribution cells. They use different supports on DAL train.
    """
    d = frame.detection.mean()
    a = frame.attribution.mean()
    both = frame.dropna(subset=["combined"])
    return dict(
        detection=float(d),
        attribution=float(a),
        proxy=float((d + a) / 2),
        paired_detection=float(both.detection.mean()),
        combined=float(both.combined.mean()),
        n_detection=int(frame.detection.count()),
        n_attribution=int(frame.attribution.count()),
        n_paired=len(both),
    )


def cluster_interval(frame, key="combined", n_draws=5000, seed=381, level=0.95):
    """Nonparametric table-cluster bootstrap, retaining all pairs per sampled table."""
    agg = frame.dropna(subset=[key]).groupby("table")[key].agg(["sum", "count"]).to_numpy()
    if len(agg) < 2:
        return [np.nan, np.nan]
    sample = np.random.default_rng(seed).integers(len(agg), size=(n_draws, len(agg)))
    sums = agg[sample].sum(1)
    q = (1 - level) * 0.5
    return np.quantile(sums[:, 0] / sums[:, 1], [q, 1 - q]).tolist()


def pooled_transfer(y, p):
    """Cross-domain diagnostic only. Cross-table calibration affects this number."""
    y = np.asarray(y)
    return np.array([auc(p[y == g, g], p[(y > 0) & (y != g), g]) for g in range(1, 10)])
