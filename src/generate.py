"""Fit open-source and reference generators on competition training rows only.

Run with the separate generator environment (.venv-gen, see README):

    .venv-gen/Scripts/python -m src.generate --tables T36 T02 --methods gc ctgan

Each generator is fitted on one table's *real training rows* (optionally a
seeded subset) and sampled once. Outputs go to data/generated/<method>/<table>.parquet
and are never committed. Numeric columns that sit on a regular lattice are
encoded as integer lattice indices before fitting, so generators that learn
integer rounding (SDV) see the discrete structure that the original, pre-
anonymisation columns most likely had. Indices are decoded afterwards.
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .data import DATA, read_table
from .features.resolution import _lattice

OUT = DATA / "generated"
SDV_METHODS = {"gc", "ctgan", "tvae", "copulagan", "gc_free", "ctgan_long"}


def encode(x: pd.DataFrame, num: list[str]):
    codec = {}
    z = x.copy()
    for c in num:
        v = x[c].to_numpy(float)
        rate, step, origin = _lattice(v)
        if rate >= 0.9 and step > 0:
            k = np.rint((v - origin) / step)
            if np.abs(origin + k * step - v).max() < 2e-6 and len(np.unique(k)) > 1:
                codec[c] = (float(step), float(origin))
                z[c] = k.astype(np.int64)
    return z, codec


def decode(z: pd.DataFrame, codec, num):
    x = z.copy()
    for c in num:
        v = pd.to_numeric(x[c], errors="coerce").to_numpy(float)
        if c in codec:
            step, origin = codec[c]
            v = origin + v * step
        x[c] = np.round(v, 6)
    return x


def snap(syn: pd.DataFrame, real: pd.DataFrame, num: list[str], reuse=0.5):
    """Post-process generated numeric columns onto the real value structure.

    G1, G2 and G4 keep real-like lattice conformity and value reuse even where
    the lattice is imperfect (a few off-grid real values) or the column is a
    non-uniform discrete set, while SDV/ARF/SMOTE outputs are continuous there
    (FINDINGS.md). Lattice columns (on-grid rate >= 0.9) are rounded to the
    lattice; discrete columns (half-split reuse >= ``reuse``) move to the
    nearest observed real value. Values stay inside the observed range only
    where they already were.
    """
    out = syn.copy()
    for c in num:
        r = real[c].to_numpy(float)
        v = out[c].to_numpy(float)
        rate, step, origin = _lattice(r)
        if rate >= 0.9 and step > 0:
            v = origin + np.rint((v - origin) / step) * step
        else:
            h = len(r) // 2
            if np.isin(r[h:], r[:h]).mean() >= reuse:
                vals = np.unique(r)
                j = np.searchsorted(vals, v).clip(1, len(vals) - 1)
                lo, hi = vals[j - 1], vals[j]
                v = np.where(np.abs(v - lo) <= np.abs(hi - v), lo, hi)
        out[c] = np.round(v, 6)
    return out


def snap_files(methods, tables, ref=True):
    """Write <method>_snap copies of existing generated files."""
    from .split import split

    for m in methods:
        for table in tables:
            src = (OUT / "ref" if ref else OUT) / m / f"{table}.parquet"
            dst = src.parent.parent / (m + "_snap") / f"{table}.parquet"
            if dst.exists():
                continue
            t = read_table(table)
            real = t.x.iloc[np.sort(split(t).ref)] if ref else t.x[t.y == 0]
            dst.parent.mkdir(parents=True, exist_ok=True)
            snap(pd.read_parquet(src), real, t.num).to_parquet(dst)
            meta = json.loads(Path(str(src) + ".json").read_text())
            Path(str(dst) + ".json").write_text(json.dumps({**meta, "method": m + "_snap", "snapped": True}))


def fit_sdv(method, z, num, cat, seed, epochs):
    from sdv.metadata import Metadata
    from sdv.single_table import (
        CopulaGANSynthesizer,
        CTGANSynthesizer,
        GaussianCopulaSynthesizer,
        TVAESynthesizer,
    )

    tab = "t"
    md = Metadata.detect_from_dataframes({tab: z}, infer_keys=None)
    for c in num:
        md.update_column(column_name=c, sdtype="numerical", table_name=tab)
    for c in cat:
        md.update_column(column_name=c, sdtype="categorical", table_name=tab)
    kw = dict(enable_gpu=True) if method != "gc" else {}
    if method == "gc":
        s = GaussianCopulaSynthesizer(md)
    elif method == "gc_free":
        s = GaussianCopulaSynthesizer(md, enforce_min_max_values=False, enforce_rounding=False,
                                      default_distribution="norm")
    elif method == "ctgan_long":
        s = CTGANSynthesizer(md, epochs=epochs * 3, **kw)
    elif method == "ctgan":
        s = CTGANSynthesizer(md, epochs=epochs, **kw)
    elif method == "tvae":
        s = TVAESynthesizer(md, epochs=epochs, **kw)
    else:
        s = CopulaGANSynthesizer(md, epochs=epochs, **kw)
    import torch

    torch.manual_seed(seed)
    np.random.seed(seed)
    s.fit({tab: z})
    return s


def design(z, num, cat):
    """Standardised numeric block plus one-hot categoricals for neighbour search."""
    parts = []
    if num:
        a = z[num].to_numpy(float)
        sd = a.std(0)
        parts.append((a - a.mean(0)) / np.where(sd > 0, sd, 1))
    for c in cat:
        parts.append(pd.get_dummies(z[c]).to_numpy(float) * 0.7071)
    return np.hstack(parts) if parts else np.zeros((len(z), 1))


def smote(z, num, cat, n, rng, k=5):
    from sklearn.neighbors import NearestNeighbors

    m = design(z, num, cat)
    nn = NearestNeighbors(n_neighbors=k + 1).fit(m)
    _, ix = nn.kneighbors(m)
    a = rng.integers(len(z), size=n)
    b = ix[a, rng.integers(1, k + 1, size=n)]
    u = rng.random(n)
    out = {}
    za = z.iloc[a].reset_index(drop=True)
    zb = z.iloc[b].reset_index(drop=True)
    for c in num:
        out[c] = za[c].to_numpy(float) + u * (zb[c].to_numpy(float) - za[c].to_numpy(float))
    for c in cat:
        # SMOTENC: most frequent level among the anchor's neighbours.
        vals = z[c].to_numpy()[ix[a, 1:]]
        out[c] = [pd.Series(r).mode().iloc[0] for r in vals]
    return pd.DataFrame(out)[list(z.columns)]


def cart(z, num, cat, n, rng, leaf=5):
    """Sequential CART synthesis with donor sampling from leaves (synthpop-like)."""
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

    cols = list(z.columns)
    codes = {c: pd.Categorical(z[c]) for c in cat}
    enc = pd.DataFrame({c: (codes[c].codes if c in cat else z[c].to_numpy(float)) for c in cols})
    syn = pd.DataFrame(index=range(n))
    first = cols[0]
    syn[first] = enc[first].to_numpy()[rng.integers(len(z), size=n)]
    for j, c in enumerate(cols[1:], 1):
        prev = cols[:j]
        t = (DecisionTreeClassifier if c in cat else DecisionTreeRegressor)(
            min_samples_leaf=leaf, random_state=int(rng.integers(1 << 30))
        )
        t.fit(enc[prev].to_numpy(), enc[c].to_numpy())
        lt = t.apply(enc[prev].to_numpy())
        ls = t.apply(syn[prev].to_numpy())
        groups = pd.Series(np.arange(len(z))).groupby(lt).apply(np.asarray).to_dict()
        target = enc[c].to_numpy()
        syn[c] = [target[groups[q][rng.integers(len(groups[q]))]] for q in ls]
    for c in cat:
        syn[c] = np.asarray(codes[c].categories)[syn[c].astype(int)]
    return syn[cols]


def independent(z, n, rng):
    return pd.DataFrame({c: z[c].to_numpy()[rng.integers(len(z), size=n)] for c in z.columns})


def generate(table, method, n, seed, epochs, ref=False):
    t = read_table(table)
    if ref:
        # Fit on the fixed real reference rows only, so calibration rows and
        # held-out real queries stay unseen by every generator.
        from .split import split

        real = t.x.iloc[np.sort(split(t).ref)].reset_index(drop=True)
    else:
        real = t.x[t.y == 0].reset_index(drop=True)
    num, cat = t.num, t.cat
    rng = np.random.default_rng(seed)
    if method in SDV_METHODS:
        z, codec = encode(real, num)
        s = fit_sdv(method, z, num, cat, seed, epochs)
        out = s.sample(num_rows=n)
        out = out[next(iter(out))] if isinstance(out, dict) else out
        syn = decode(out, codec, num)
    elif method == "smote":
        syn = decode(smote(real, num, cat, n, rng), {}, num)
    elif method == "smote_int":
        z, codec = encode(real, num)
        g = smote(z, num, cat, n, rng)
        for c in codec:
            g[c] = np.rint(g[c])
        syn = decode(g, codec, num)
    elif method in ("arf", "arf_int"):
        if not hasattr(np, "in1d"):  # arfpy 0.1.1 predates NumPy 2.4
            np.in1d = np.isin
        from arfpy import arf

        z, codec = encode(real, num) if method == "arf_int" else (real.copy(), {})
        for c in cat:
            z[c] = z[c].astype("category")
        for c in codec:
            z[c] = z[c].astype(float)
        np.random.seed(seed)
        model = arf.arf(x=z, verbose=False)
        model.forde()
        g = model.forge(n=n)
        for c in codec:
            g[c] = np.rint(g[c].astype(float))
        for c in cat:
            g[c] = g[c].astype(str)
        syn = decode(g, codec, num)
    elif method.startswith("sc_"):
        # synthcity plugins (separate .venv-sc environment, CPU torch).
        from synthcity.plugins import Plugins
        from synthcity.utils.reproducibility import enable_reproducible_results

        enable_reproducible_results(seed)
        z, codec = encode(real, num)
        for c in codec:
            z[c] = z[c].astype(float)
        plugin = Plugins().get(method[3:], random_state=seed)
        plugin.fit(z)
        g = plugin.generate(count=n).dataframe()
        for c in codec:
            g[c] = np.rint(g[c].astype(float))
        syn = decode(g[list(real.columns)], codec, num)
    elif method == "cart":
        syn = decode(cart(real, num, cat, n, rng), {}, num)
    elif method == "indep":
        syn = decode(independent(real, n, rng), {}, num)
    else:
        raise ValueError(method)
    return syn[list(t.x.columns)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tables", nargs="+", required=True)
    p.add_argument("--methods", nargs="+", required=True)
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--seed", type=int, default=20261214)
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--tag", default="")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--ref", action="store_true", help="fit on split reference rows only")
    p.add_argument("--snap", action="store_true", help="write <method>_snap copies of existing files")
    a = p.parse_args()
    if a.tables == ["all"]:
        from .data import TABLES

        a.tables = list(TABLES)
    if a.snap:
        snap_files(a.methods, a.tables, a.ref)
        return
    warnings.filterwarnings("ignore")
    for table in a.tables:
        for m in a.methods:
            name = m + a.tag
            path = (OUT / "ref" if a.ref else OUT) / name / f"{table}.parquet"
            if path.exists() and not a.overwrite:
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            start = time.perf_counter()
            syn = generate(table, m, a.n, a.seed, a.epochs, a.ref)
            syn.to_parquet(path)
            meta = dict(table=table, method=m, n=a.n, seed=a.seed, epochs=a.epochs, ref=a.ref,
                        seconds=round(time.perf_counter() - start, 2))
            Path(str(path) + ".json").write_text(json.dumps(meta))
            print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
