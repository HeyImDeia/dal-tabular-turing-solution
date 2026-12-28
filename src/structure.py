"""Check whether rounded values could be aggregates of the same observations.

Fit column lattices exclusively on the real support in src.split.  The
schema-specific hypotheses are equations suggested by the training tables.
Use the same equations on all rows, including the held-out real controls.
No ID, row order or manually assigned test labels enter a prediction.
"""

from __future__ import annotations

import argparse
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from .data import REPORTS, TABLES, read_table
from .export import query_frame
from .features.lattice import estimate
from .split import SEED, split
from .tracking import load_pred, record

# The first two numbers define the count column and the offset of its
# training minimum. Remaining triples are (column, fixed-point scale, origin).
# For example T28 has percentages rounded to 1/10000 and a count starting at 8.
RATES = {
    "T01": (16, 5, [(8, 100000, 99217), (23, 10000, 0)]),
    "T12": (28, 4, [(4, 100000, 0), (11, 100000, 0), (25, 100000, 0)]),
    "T19": (8, 4, [(1, 10000, 0), (13, 10000, 0)]),
    "T20": (8, 6, [(1, 1000, 0), (2, 10000, 0), (3, 10000, 0)]),
    "T21": (3, 8, [(5, 100000, 0), (13, 1000000, 0)]),
    "T28": (1, 8, [(3, 10000, 0), (6, 1000, 3444), (12, 10000, 0)]),
    "T34": (2, 6, [(3, 100000, 0), (4, 10000, 0)]),
    "T35": (14, 8, [(12, 1000000, 0)]),
}
ROOT_PAIRS = {"T03": (2, 3), "T13": (10, 3), "T16": (3, 7)}
COMMON = {
    "T22": (9, [(5, 100000), (8, 100000)]),
    "T24": (6, [(1, 10000), (5, 100000), (14, 10000)]),
}


def rate_ok(value, n, scale):
    """Can round(scale * k/n) equal value for an integer k? Allow either tie."""
    remainder = (value * n) % scale
    return (n > 0) & (2 * np.minimum(remainder, scale - remainder) <= n)


def root_error(a, b):
    """Deviation from b = sqrt(n) * a after half-unit rounding on both sides."""
    r = np.sqrt(np.maximum(1, np.rint((b / np.maximum(a, 1)) ** 2)))
    return np.where((a < 0) | (b < 0), 1e6, np.abs(b - a * r) / (1 + r))


def moment_support(mean, sd, other, max_count=3500):
    """Smallest integer total consistent with a rounded mean and sample SD.

    If the unknown integer observations sum to S, their sum of squares Q
    must have the same parity as S and cannot exceed S squared for nonnegative
    observations. Test a third quantity rounded over n+1 observations. Work
    in blocks and examine only counts that match the mean.
    """
    n = np.arange(2, max_count + 1, dtype=np.int64)
    out = np.full(len(mean), np.inf)
    for i in range(0, len(mean), 128):
        k, j = np.nonzero(rate_ok(mean[i : i + 128, None], n, 100000))
        k = k + i
        count = n[j]
        total = np.rint(mean[k] * count / 100000)
        expected = total**2 / count + (count - 1) * (sd[k] / 10000) ** 2
        sq = 2 * np.rint((expected - total) / 2) + total
        var = (sq - total**2 / count) / (count - 1)
        good = (
            (total >= 0)
            & (var >= -1e-10)
            & (sq <= total**2)
            & (np.abs(np.sqrt(np.maximum(0, var)) * 10000 - sd[k]) <= 0.50001)
            & rate_ok(other[k], count + 1, 4000)
        )
        np.minimum.at(out, k[good], total[good])
    return out


def common_denominator(count, rates):
    """How far is the nearest joint denominator from a noisy observed count?"""
    expected = 0.91 * np.maximum(count + 9, 1)
    spread = np.sqrt(0.09 * np.maximum(count + 9, 1))
    # Search only the range where the resulting standardised distance matters.
    width = min(400, int(np.ceil(7 * spread.max())) + 1)
    n = np.rint(expected).astype(np.int64)[:, None] + np.arange(-width, width + 1)
    valid = n > 0
    for v, scale in rates:
        valid &= rate_ok(v[:, None], n, scale)
    return np.where(valid, np.abs(expected[:, None] - n) / spread[:, None], np.inf).min(1)


class Measurements:
    def __init__(self, table, ref):
        self.table = table
        self.ref = ref
        self.units = {}
        self.grids = {}

    def __getitem__(self, column):
        if column not in self.units:
            x = self.table.x[f"f{column:02d}"].to_numpy()
            model = estimate(x[self.ref])
            if model.support < 0.7:
                raise ValueError(f"Unreliable measurement {self.table.name} f{column:02d} {model}")
            z, _ = model.decode(x)
            self.units[column] = z - z[self.ref].min()
            self.grids[column] = model
        return self.units[column]


def checks(table, ref):
    """Boolean inconsistencies and graded evidence, computed without query labels."""
    name = table.name
    a = Measurements(table, ref)
    out = {}
    if name in RATES:
        k, offset, terms = RATES[name]
        n = a[k] + offset
        failures = [~rate_ok(a[col] - start, n, scale) for col, scale, start in terms]
        out["rate"] = np.any(failures, axis=0)
        if len(terms) > 1:
            out["multiple"] = np.sum(failures, axis=0) >= 2
    if name in ROOT_PAIRS:
        x, z = ROOT_PAIRS[name]
        out["root"] = root_error(a[x], a[z]) > 0.50001
    if name in COMMON:
        k, terms = COMMON[name]
        error = common_denominator(a[k], [(a[col], scale) for col, scale in terms])
        out["denominator"] = error > 4.6
        out["unusual"] = error > 3.2
    if name == "T09":
        average = np.maximum(a[4] + 4348, 1)
        total = a[14] + 1
        n = 1 + np.rint(total * 100000 / average).astype(np.int64)
        out["span"] = (n < 2) | (np.abs(average * (n - 1) - 100000 * total) * 2 > n - 1)
        out["rate"] = ~(
            rate_ok(a[5], n, 10000) & rate_ok(a[12], n, 100000) & rate_ok(a[22], n, 100000)
        )
    if name == "T17":
        minimum = moment_support(a[14], a[10], a[8] + 2018)
        # In the reference data the inferred totals are bounded by a short time span.
        finite = minimum[ref][np.isfinite(minimum[ref])]
        limit = np.ceil(np.quantile(finite, 0.999) * 1.05)
        out["moment"] = minimum > limit
        out["impossible"] = minimum > np.maximum(limit, 365)
    if name == "T29":
        # The observed rates have small integer denominators.
        out["fraction"] = ~rate_ok(a[1][:, None], np.arange(1, 224), 100000).any(1)
    return out


def evidence(table, ref):
    failures = checks(table, ref)
    values = np.zeros(len(table.y))
    details = []
    for key, bad in failures.items():
        # Strength is capped and shrunk when real reference rows also fail.
        rate = (bad[ref].sum() + 0.5) / (len(ref) + 1)
        gain = np.clip(np.log(0.45 / rate), 0, 7.0)
        values = np.maximum(values, bad * gain)
        details.append((table.name, key, len(ref), int(bad[ref].sum()), gain))
    return values, details


def build(seed=SEED):
    values, meta, info = [], [], []
    for name in TABLES:
        table = read_table(name)
        s = split(table, seed)
        score, notes = evidence(table, s.ref)
        meta.append(table.ids[s.query])
        values.append(score[s.query])
        info.extend(notes)
    details = pd.DataFrame(info, columns=["table", "rule", "n_reference", "misses", "log_gain"])
    return np.concatenate(meta), np.concatenate(values), details


def adjust(p, value, weight=0.9):
    """Modify only detection, never changing rows without positive evidence."""
    pred = p.copy()
    sel = value > 0
    pred[sel, 0] = expit(logit(p[sel, 0].clip(1e-8, 1 - 1e-8)) + weight * value[sel])
    return pred


def run(tag="K19", base="K18b", weight=0.9):
    start = perf_counter()
    frame = query_frame()
    ids, value, details = build()
    if not np.array_equal(ids, frame.id):
        raise ValueError("Unexpected query order")
    print(details.round(4).to_string(index=False))
    REPORTS.mkdir(parents=True, exist_ok=True)
    details.to_csv(REPORTS / f"arithmetic_{tag}.csv", index=False)
    original = load_pred(base, frame)
    pred = adjust(original, value, weight)
    if not np.array_equal(original[:, 1:], pred[:, 1:]):
        raise ValueError("Attribution was modified")
    record(
        tag,
        frame,
        pred,
        start,
        "Increase detection for violations of empirical arithmetic constraints.",
        "Base detection log odds plus real-reference evidence",
        "Reference lattices, shared counts, rounded ratios and second moments",
        dict(base=base, weight=weight, split_seed=SEED, test_predictions=True),
        protocol="base + reference checks",
        notes="Some rules were developed during inspection of labeled cells. Local results "
        "are exploratory. No query labels are used to calculate evidence.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag", nargs="?", default="K19")
    parser.add_argument("--base", default="K18b")
    parser.add_argument("--weight", type=float, default=0.9)
    run(**vars(parser.parse_args()))
