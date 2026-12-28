"""Fixed real support, calibration, and query rows for each table."""

from dataclasses import dataclass

import numpy as np

from .data import Table

SEED = 20261214


@dataclass
class Split:
    ref: np.ndarray
    cal: np.ndarray
    query: np.ndarray


def split(t: Table, seed=SEED):
    # Shuffle each role without consulting features. All non-reference queries
    # are exchangeable inputs to transductive feature code.
    rng = np.random.default_rng([seed, t.index])
    r = rng.permutation(np.flatnonzero(t.y == 0))
    n = max(1, len(r) // 10)
    ref, cal, hold = r[2 * n :], r[n : 2 * n], r[:n]
    q = rng.permutation(np.r_[hold, np.flatnonzero(t.y != 0)])
    return Split(ref, cal, q)


def folds(table):
    """Hold out all transferable model labels of a target table at once."""
    for t in np.unique(table):
        yield np.flatnonzero((table != t)), np.flatnonzero(table == t)
