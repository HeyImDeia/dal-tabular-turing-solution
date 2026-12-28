"""Convert ID-aligned local scores into a checked, sample-ordered CSV."""

import argparse
import json

import numpy as np

from .data import ROOT, TABLES, read_table, write_submission
from .split import SEED, split
from .tracking import load_pred


def query_frame(seed=SEED):
    import pandas as pd

    parts = []
    for name in TABLES:
        t = read_table(name)
        s = split(t, seed)
        ix = s.query
        parts.append(pd.DataFrame(dict(table=t.index, y=t.y[ix], id=t.ids[ix])))
    return pd.concat(parts, ignore_index=True)


def export(tag, filename="submission.csv"):
    run = json.loads((ROOT / "experiments" / tag / "run.json").read_text(encoding="utf-8"))
    if not run["params"].get("test_predictions", True):
        raise ValueError("This experiment is validation-only")
    f = query_frame(run["params"].get("split_seed", SEED))
    mask = f.y.to_numpy() == -1
    p = load_pred(tag, f)[mask]
    if np.ptp(p[:, 0]) < 1e-8:
        raise ValueError("Constant detection scores")
    return write_submission(f.id.to_numpy()[mask], p, filename)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("--filename", default="submission.csv")
    export(**vars(parser.parse_args()))
