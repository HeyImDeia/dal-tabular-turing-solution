"""Save local predictions, versioned aggregate metrics and table-level uncertainty."""

import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from time import perf_counter

import numpy as np

from .data import MODELS, ROOT
from .metric import cluster_interval, pairs, pooled_transfer, summarize
from .split import SEED


def source_hash():
    h = hashlib.sha256()
    for path in sorted((ROOT / "src").rglob("*.py")):
        h.update(path.name.encode())
        h.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


def record(
    tag, f, p, start, hypothesis, model, features, params, protocol="LOTO", seed=SEED, notes=""
):
    if not np.isfinite(p).all() or len(f) != len(p) or not f.id.is_unique:
        raise ValueError("Malformed or incomplete predictions")
    elapsed = perf_counter() - start
    folder = (
        MODELS / "replay" if os.environ.get("DAL_REPLAY") == "1" else ROOT / "experiments"
    ) / tag
    folder.mkdir(exist_ok=True, parents=True)
    MODELS.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(MODELS / f"{tag}.npz", ids=f.id.to_numpy(dtype=str), pred=p)
    valid = f.y.to_numpy() >= 0
    t, y = f.table.to_numpy()[valid], f.y.to_numpy()[valid]
    details = pairs(t, y, p[valid])
    stats = summarize(details)
    other = pooled_transfer(y, p[valid])
    stats["transfer"] = float(np.mean(other))
    details.to_csv(folder / "pairs.csv", index=False, float_format="%.9f")
    gb = details.groupby("g")[["detection", "attribution", "combined"]].mean()
    gb["transfer"] = [other[g - 1] for g in gb.index]
    gb.to_csv(folder / "generators.csv", float_format="%.9f")
    tables = details.groupby("table")[["detection", "attribution", "combined"]].mean()
    tables.to_csv(folder / "tables.csv", float_format="%.9f")
    try:
        git_base = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        git_base = None
    summary = dict(
        id=tag,
        at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        git_base=git_base,
        source_sha256_prefix=source_hash(),
        hypothesis=hypothesis,
        model=model,
        features=features,
        params=params,
        seed=seed,
        protocol=protocol,
        seconds=round(elapsed, 3),
        metrics=stats,
        table_bootstrap_95={
            k: cluster_interval(details, k) for k in ["detection", "attribution", "combined"]
        },
        notes=notes,
    )
    (folder / "run.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(
        tag,
        " ".join(f"{k}={v:.5f}" for k, v in stats.items() if not k.startswith("n_")),
        f"{elapsed:.1f}s",
        flush=True,
    )
    return stats


def load_pred(tag, frame):
    with np.load(MODELS / f"{tag}.npz", allow_pickle=False) as data:
        if not np.array_equal(frame.id.to_numpy(), data["ids"]):
            raise ValueError(f"IDs are not aligned for {tag}")
        return data["pred"]
