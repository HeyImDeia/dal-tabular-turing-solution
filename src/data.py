"""Read the official files, keeping row identifiers out of the feature matrix."""

from __future__ import annotations

import hashlib
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
CACHE = DATA / "processed"
MODELS = ROOT / "models"
SUBS = ROOT / "submissions"
REPORTS = ROOT / "reports"
SLUG = "dal-tabular-turing"
TABLES = tuple(f"T{t:02d}" for t in range(1, 39))
GENERATORS = tuple(f"G{g}" for g in range(1, 10))
LABELS = ("real", *GENERATORS)
COLUMNS = ("row_id", "synthetic", *GENERATORS)
ARCHIVE_SHA256 = "3f86fc9c2fa218b8fd17d73939138fb7b1917a47eb7be61d8a99cd6da480e01b"


@dataclass
class Table:
    name: str
    ids: np.ndarray
    y: np.ndarray  # -1 test, 0 real, 1..9 known generator
    x: pd.DataFrame

    @property
    def num(self):
        return self.x.select_dtypes(include="number").columns.tolist()

    @property
    def cat(self):
        return self.x.select_dtypes(exclude="number").columns.tolist()

    @property
    def index(self):
        return int(self.name[1:])


def read_table(name: str) -> Table:
    if name not in TABLES:
        raise ValueError(name)
    train, test = [
        pd.read_csv(RAW / split / f"{name}.csv", dtype={"row_id": str})
        for split in ("train", "test")
    ]
    labels = pd.Categorical(train.pop("label"), categories=LABELS).codes
    if (labels < 0).any() or not train.columns.equals(test.columns):
        raise ValueError(f"Bad labels or schema in {name}")
    x = pd.concat([train, test], ignore_index=True)
    ids = x.pop("row_id")
    if ids.isna().any() or not ids.is_unique or not all(c.startswith("f") for c in x):
        raise ValueError(f"Unexpected IDs or columns in {name}")
    return Table(name, ids.to_numpy(), np.r_[labels, np.full(len(test), -1, dtype=np.int8)], x)


def template():
    sample = pd.read_csv(RAW / "sample_submission.csv", dtype={"row_id": str})
    if (
        tuple(sample.columns) != COLUMNS
        or not sample.row_id.is_unique
        or sample.row_id.isna().any()
    ):
        raise ValueError("Unexpected sample submission")
    return sample


def validate_submission(frame, sample=None):
    if sample is None:
        sample = template()
    if tuple(frame.columns) != COLUMNS:
        raise ValueError("Submission schema or column order is wrong")
    if (
        not frame.row_id.is_unique
        or frame.row_id.isna().any()
        or set(frame.row_id) != set(sample.row_id)
        or len(frame) != len(sample)
    ):
        raise ValueError("Missing, unknown or duplicate row IDs")
    pred = frame.iloc[:, 1:].to_numpy(dtype=float)
    if not np.isfinite(pred).all():
        raise ValueError("Non-finite predictions")
    if ((pred < 0) | (pred > 1)).any():
        raise ValueError("Expected local scores in [0,1]")


def write_submission(ids, pred, filename="submission.csv"):
    SUBS.mkdir(parents=True, exist_ok=True)
    sample = template()
    frame = pd.DataFrame(pred, columns=COLUMNS[1:])
    frame.insert(0, "row_id", ids)
    validate_submission(frame, sample)
    frame = frame.set_index("row_id").loc[sample.row_id].reset_index()
    output = SUBS / filename
    tmp = output.with_suffix(".tmp")
    frame.to_csv(tmp, index=False, float_format="%.12g", lineterminator="\n")
    saved = pd.read_csv(tmp, dtype={"row_id": str})
    validate_submission(saved, sample)
    if not saved.row_id.equals(sample.row_id):
        raise ValueError("Submission order mismatch")
    tmp.replace(output)
    print(f"{output}  rows={len(saved)}  sha256={hashlib.sha256(output.read_bytes()).hexdigest()}")
    return output


def prepare():
    for path in (RAW, CACHE, MODELS, SUBS, REPORTS):
        path.mkdir(exist_ok=True, parents=True)
    archive = RAW / f"{SLUG}.zip"
    if not archive.exists():
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
        from kaggle import api

        api.competition_download_files(SLUG, path=str(RAW), quiet=True)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest != ARCHIVE_SHA256:
        raise ValueError(f"Archive has changed ({digest}). Check the competition version first.")
    with zipfile.ZipFile(archive) as z:
        expected = {f"{s}/{t}.csv" for t in TABLES for s in ["train", "test"]}
        expected.add("sample_submission.csv")
        if set(z.namelist()) != expected or z.testzip() is not None:
            raise ValueError("Unexpected archive contents")
        z.extractall(RAW)
    all_ids, test_ids = [], []
    for name in TABLES:
        tab = read_table(name)
        all_ids.extend(tab.ids)
        test_ids.extend(tab.ids[tab.y == -1])
    if len(all_ids) != len(set(all_ids)) or set(template().row_id) != set(test_ids):
        raise ValueError("ID coverage failed")
    print(f"Verified {digest}  train={len(all_ids) - len(test_ids)}  test={len(test_ids)}")


if __name__ == "__main__":
    prepare()
