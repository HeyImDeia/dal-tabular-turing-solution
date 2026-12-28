"""Evidence from rounded sample standard deviations of integer measurements.

T06, T23 and T36 share a two-numeric-column schema. In part of each
population a count (or total) and an SD have to agree. The probability of
this pattern depends strongly on the categorical context, so use a soft
likelihood ratio, fitted on training-real reference rows only.
"""

from functools import lru_cache

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder

from .structure import Measurements

COUNT_TABLES = {"T06", "T23", "T36"}


@lru_cache(maxsize=4)
def feasible_sd(scale, max_count=50, max_total=51):
    """Reachable sample SDs by count and total for nonnegative integer inputs.

    Dynamic programming stores all possible sums of squares for each total.
    With count n and total S, SD^2 = (sum_of_squares - S^2/n) / (n-1).
    """
    possible = [{0}] + [set() for _ in range(max_total)]
    width = int(np.ceil(scale * max_total / np.sqrt(2))) + 1
    by_count = np.zeros((max_count + 1, width), bool)
    by_total = np.zeros((max_total + 1, width), bool)
    for n in range(1, max_count + 1):
        new = []
        for total in range(max_total + 1):
            sums = {k + (total - j) ** 2 for j in range(total + 1) for k in possible[j]}
            new.append(sums)
            if n < 2:
                continue
            variance = (np.asarray(list(sums)) - total**2 / n) / (n - 1)
            sd = np.rint(scale * np.sqrt(np.maximum(0, variance))).astype(int)
            by_count[n, sd] = True
            by_total[total, sd] = True
        possible = new
    return by_count, by_total


def likelihood(table, ref):
    """Compare a real context model with a perturbed measurement distribution."""
    a = Measurements(table, ref)
    name = table.name
    if name not in COUNT_TABLES:
        raise ValueError(name)
    scale = 1000 if name == "T23" else 100
    by_count, by_total = feasible_sd(scale)
    if name == "T06":
        x = a[5]
        count = np.rint(a[9] / 100).astype(int)
        grid, eligible = by_total, count * 100 == a[9]
        fit = ref
    else:
        x, count = (a[10], a[4]) if name == "T23" else (a[1], a[10])
        grid, eligible = by_count, count >= 2
        fit = ref[eligible[ref]]
    x0 = x.clip(0, grid.shape[1] - 1)
    c0 = count.clip(0, len(grid) - 1)
    match = grid[c0, x0] & eligible & (x == x0) & (count == c0)
    encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    cat = table.x[table.cat]
    raw = encoder.fit(cat.iloc[ref]).transform(cat)
    design = np.column_stack(
        (
            raw,
            np.log1p(count.clip(0)),
            np.log1p(x.clip(0)),
            np.minimum(1, x / scale),
            count <= 1,
            count == 2,
        )
    )
    tree = ExtraTreesClassifier(
        n_estimators=250, min_samples_leaf=9, max_features=0.65, n_jobs=3, random_state=952
    )
    lr = LogisticRegression(C=2, max_iter=500)
    probs = [m.fit(design[fit], match[fit]).predict_proba(design)[:, 1] for m in [tree, lr]]
    p = np.clip(np.mean(probs, 0), 0.01, 0.99)
    # Estimate how frequently a smooth alternative would hit the same support.
    window = np.arange(-scale // 4, scale // 4 + 1)
    near = np.abs(x0[:, None] + window).clip(0, grid.shape[1] - 1)
    smooth = grid[c0[:, None], near].mean(1)
    if name == "T06":
        smooth *= 0.12
    alt = 0.65 * smooth.clip(0.001, 0.98) + 0.10 * p + 0.25 * np.mean(match[fit])
    signal = np.where(match, np.log(alt / p), np.log((1 - alt) / (1 - p)))
    if name == "T06":
        signal += 1.5 * (eligible & ~match)
        signal *= 0.7
    else:
        signal[~eligible] = 0
    return signal
