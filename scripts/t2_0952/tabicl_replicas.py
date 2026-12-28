"""100% Label-Free Per-Table TabICLv2 Multi-Replica Classifier across all 38 tables.

For each table T, trains TabICLv2 strictly on s.ref + ref-fitted open-source generators
(data/generated/ref/*) + label-free G2 block-factorized replicas (cut1 & freecut).
Zero test rows, zero hold-out reals, zero labels enter training!

Produces:
- Pass A (10-way Core Replicas, raw + rank-normal):
  [real, g2_cut1, arf_int_snap, tvae_snap, smote_int_snap, ctgan, copulagan, gc, sc_ddpm_snap, argn_ps]
- Pass B (8-way Fine Replicas, raw):
  [real, g2_free, sc_arf_snap, cart, sc_nflow, sc_bayesian_network, sc_pategan, indep]

Saved to scratch/t1_forensics/g7/tabicl_replicas.npz aligned to query_frame().
"""
from __future__ import annotations

import gc
import json
import os
import sys
import warnings
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.special import ndtri

sys.path.insert(0, ".")
sys.path.insert(0, "scratch/challenge/icldeps")
os.environ["HF_HUB_OFFLINE"] = "1"
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

import torch
from tabicl import TabICLClassifier

from src.data import TABLES, read_table
from src.export import query_frame
from src.features.core import ranks
from src.split import split

CKPT = Path("scratch/challenge/tabicl-classifier-v2-20260212.ckpt")
OUT = Path("scratch/t1_forensics/g7/tabicl_replicas.npz")

PASS_A = ["real", "g2_cut1", "arf_int_snap", "tvae_snap", "smote_int_snap",
          "ctgan", "copulagan", "gc", "sc_ddpm_snap", "argn_ps"]
PASS_B = ["real", "g2_free", "sc_arf_snap", "cart", "sc_nflow",
          "sc_bayesian_network", "sc_pategan", "indep"]


def make_block_replica(ref_df, cols, lab, n_rep, rng):
    """Sample independent rows from ref_df for each distinct block in lab."""
    n_ref = len(ref_df)
    uniq = np.unique(lab)
    if len(uniq) <= 1:
        # Fallback: split columns in half
        lab = np.arange(len(cols)) % 2
        uniq = np.array([0, 1])
    base_idx = rng.integers(0, n_ref, size=n_rep)
    out = ref_df.iloc[base_idx].reset_index(drop=True).copy()
    for b in uniq[1:]:
        idx_b = rng.integers(0, n_ref, size=n_rep)
        same = idx_b == base_idx
        idx_b[same] = (idx_b[same] + 1) % n_ref
        for c, l in zip(cols, lab):
            if l == b:
                out[c] = ref_df[c].iloc[idx_b].to_numpy()
    return out


def encode_table(dfs, t, mode="raw", n_ref_for_rank=None):
    """Concatenate list of DataFrames and encode numeric + categorical columns cleanly."""
    all_df = pd.concat(dfs, ignore_index=True)
    num_cols = list(t.num)
    cat_cols = list(t.cat)
    parts = []
    if num_cols:
        X = all_df[num_cols].to_numpy(float, copy=True)
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        if mode == "rank":
            assert n_ref_for_rank is not None
            # Rank strictly against the first n_ref_for_rank rows (= s.ref!)
            U = ranks(X, n_ref_for_rank)
            X = ndtri(np.clip(U, 1e-4, 1 - 1e-4))
        parts.append(X.astype(np.float32))
    if cat_cols:
        C_list = []
        for c in cat_cols:
            codes, _ = pd.factorize(all_df[c].astype(str), sort=True)
            C_list.append(codes.astype(np.float32)[:, None])
        parts.append(np.concatenate(C_list, axis=1))
    M = np.concatenate(parts, axis=1)
    # Split back
    out = []
    pos = 0
    for d in dfs:
        out.append(M[pos:pos + len(d)])
        pos += len(d)
    return out


def run_tabicl(clf, X_tr, y_tr, X_q, bs=1024):
    clf.fit(X_tr, y_tr)
    probs = []
    for i in range(0, len(X_q), bs):
        probs.append(clf.predict_proba(X_q[i:i + bs]))
    P = np.vstack(probs)
    # Align to classes 0..K-1
    return P, clf.classes_


def main():
    t_start = perf_counter()
    qf = query_frame()
    fids = qf.id.to_numpy(str)
    ftab = qf.table.to_numpy()

    cut1 = np.load("scratch/challenge/cut1.npz")
    freecut = json.load(open("scratch/t1_forensics/g2/freecut_test.json"))

    P_a_raw = np.zeros((len(qf), len(PASS_A)), dtype=np.float32)
    P_a_rnk = np.zeros((len(qf), len(PASS_A)), dtype=np.float32)
    P_b_raw = np.zeros((len(qf), len(PASS_B)), dtype=np.float32)

    # Reuse single loaded model object (fast!)
    class FastCls(TabICLClassifier):
        def _load_model(self):
            if not hasattr(self, "model_"):
                super()._load_model()

    clf = FastCls(
        model_path=CKPT,
        allow_auto_download=False,
        device="cuda",
        n_estimators=4,
        batch_size=4,
        random_state=20261217,
        n_jobs=1,
        norm_methods=["none", "power"],
        use_amp=True,
        kv_cache=False,
    )

    m_per_cls = 300  # 10 classes * 300 = 3,000 train rows (ideal sweet spot for TabICLv2!)

    for ti, name in enumerate(TABLES, 1):
        t0 = perf_counter()
        t = read_table(name)
        s = split(t)
        cols = list(t.x.columns)
        fi = np.flatnonzero(ftab == ti)
        assert (t.ids[s.query].astype(str) == fids[fi]).all()

        ref_df = t.x.iloc[s.ref][cols].reset_index(drop=True)
        q_df = t.x.iloc[s.query][cols].reset_index(drop=True)
        rng = np.random.default_rng(2026000 + ti)

        # Subsample real ref to m_per_cls (up to len(ref))
        n_real = min(m_per_cls, len(ref_df))
        real_sub = ref_df.iloc[rng.choice(len(ref_df), n_real, replace=False)].reset_index(drop=True)

        # Build G2 block replicas
        lab_c1 = (cut1[name] > 0).astype(int)
        g2_c1 = make_block_replica(ref_df, cols, lab_c1, m_per_cls, rng)
        lab_fc = np.asarray(freecut[name]["G2"]["lab"], dtype=int)
        if len(np.unique(lab_fc)) <= 1:
            lab_fc = lab_c1
        g2_fc = make_block_replica(ref_df, cols, lab_fc, m_per_cls, rng)

        def load_gen(gname):
            if gname == "real":
                return real_sub
            if gname == "g2_cut1":
                return g2_c1
            if gname == "g2_free":
                return g2_fc
            p = Path(f"data/generated/ref/{gname}/{name}.parquet")
            if not p.exists():
                return None
            d = pd.read_parquet(p)[cols]
            if len(d) == 0:
                return None
            if len(d) > m_per_cls:
                d = d.iloc[rng.choice(len(d), m_per_cls, replace=False)]
            return d.reset_index(drop=True)

        # --- Pass A (raw + rank) ---
        dfs_a = [ref_df]  # index 0 is full ref_df for exact rank calibration
        valid_a = []
        for ci, gname in enumerate(PASS_A):
            d = load_gen(gname)
            if d is not None and len(d) >= 20:
                dfs_a.append(d)
                valid_a.append(ci)
        dfs_a.append(q_df)

        mats_raw = encode_table(dfs_a, t, mode="raw")
        X_tr = np.vstack(mats_raw[1:-1])
        y_tr = np.concatenate([np.full(len(m), ci, dtype=np.int64) for m, ci in zip(mats_raw[1:-1], valid_a)])
        X_q = mats_raw[-1]
        P, cl = run_tabicl(clf, X_tr, y_tr, X_q)
        for j, ci in enumerate(cl):
            P_a_raw[fi, int(ci)] = P[:, j]

        mats_rnk = encode_table(dfs_a, t, mode="rank", n_ref_for_rank=len(ref_df))
        X_tr_r = np.vstack(mats_rnk[1:-1])
        X_q_r = mats_rnk[-1]
        Pr, clr = run_tabicl(clf, X_tr_r, y_tr, X_q_r)
        for j, ci in enumerate(clr):
            P_a_rnk[fi, int(ci)] = Pr[:, j]

        # --- Pass B (raw) ---
        dfs_b = [ref_df]
        valid_b = []
        for ci, gname in enumerate(PASS_B):
            d = load_gen(gname)
            if d is not None and len(d) >= 20:
                dfs_b.append(d)
                valid_b.append(ci)
        dfs_b.append(q_df)
        mats_b = encode_table(dfs_b, t, mode="raw")
        X_tr_b = np.vstack(mats_b[1:-1])
        y_tr_b = np.concatenate([np.full(len(m), ci, dtype=np.int64) for m, ci in zip(mats_b[1:-1], valid_b)])
        X_q_b = mats_b[-1]
        Pb, clb = run_tabicl(clf, X_tr_b, y_tr_b, X_q_b)
        for j, ci in enumerate(clb):
            P_b_raw[fi, int(ci)] = Pb[:, j]

        dt = perf_counter() - t0
        if ti <= 3 or ti % 5 == 0 or ti == 38:
            print(f"[{ti:02d}/38] {name} n_q={len(fi)} cols={len(cols)} {dt:.1f}s (total {perf_counter()-t_start:.1f}s)", flush=True)
        if ti % 10 == 0:
            torch.cuda.empty_cache()
            gc.collect()

    np.savez_compressed(
        OUT,
        ids=fids,
        P_a_raw=P_a_raw,
        P_a_rnk=P_a_rnk,
        P_b_raw=P_b_raw,
        pass_a=np.array(PASS_A, dtype=str),
        pass_b=np.array(PASS_B, dtype=str),
    )
    print(f"Saved {OUT} in {perf_counter()-t_start:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
