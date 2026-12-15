"""
data/temporal_ingest.py

Downloads and prepares the OpenML Electricity (Elec2) dataset:
45,312 chronological half-hourly records from the Australian NSW
Electricity Market with real non-stationary concept and covariate drift.

Chronological splits (no shuffling, zero temporal leakage):
  - elec2_train.parquet  : first 50% (22,656 rows)
  - elec2_val.parquet    : next 15%  (6,797 rows)
  - elec2_stream.parquet : final 35% (15,859 rows across regime shifts)
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import pandas as pd
from sklearn.datasets import fetch_openml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)

RAW_DIR = Path("data/raw")
FEATURE_STORE = Path(os.getenv("FEATURE_STORE_DIR", "data/feature_store"))
RAW_ELEC2_FILE = RAW_DIR / "elec2.parquet"

ELEC2_FEATURES = [
    "date",
    "day",
    "period",
    "nswprice",
    "nswdemand",
    "vicprice",
    "vicdemand",
    "transfer",
]
ELEC2_TARGET = "target"


def download_elec2(dest: Path = RAW_ELEC2_FILE) -> pd.DataFrame:
    """Download OpenML Elec2 (id=151) and cache as parquet."""
    if dest.exists():
        log.info("Loaded cached Elec2 dataset from %s", dest)
        return pd.read_parquet(dest)

    log.info("Downloading OpenML Elec2 (data_id=151)...")
    dataset = fetch_openml(data_id=151, as_frame=True, parser="auto")
    df = dataset.frame.copy()

    df["target"] = (df["class"].astype(str).str.upper() == "UP").astype(int)
    df = df.drop(columns=["class"])
    df["day"] = pd.to_numeric(df["day"], errors="coerce").fillna(0).astype(int)
    for col in [
        "date",
        "period",
        "nswprice",
        "nswdemand",
        "vicprice",
        "vicdemand",
        "transfer",
    ]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna().reset_index(drop=True)

    dest.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(dest, index=False)
    log.info("Saved %d rows to %s", len(df), dest)
    return df


def build_chronological_splits(
    df: pd.DataFrame,
    feature_store: Path = FEATURE_STORE,
    train_frac: float = 0.50,
    val_frac: float = 0.15,
) -> dict[str, Path]:
    """Split Elec2 strictly by chronological order (no random shuffling)."""
    n = len(df)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))

    splits = {
        "train": df.iloc[:train_end].reset_index(drop=True),
        "val": df.iloc[train_end:val_end].reset_index(drop=True),
        "stream": df.iloc[val_end:].reset_index(drop=True),
    }

    feature_store.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for name, split_df in splits.items():
        out_path = feature_store / f"elec2_{name}.parquet"
        split_df.to_parquet(out_path, index=False)
        paths[name] = out_path
        log.info(
            "Saved elec2_%s: %d rows (positive_rate=%.3f) -> %s",
            name,
            len(split_df),
            float(split_df[ELEC2_TARGET].mean()),
            out_path,
        )
    return paths


def load_elec2_split(split: str, feature_store: Path = FEATURE_STORE) -> pd.DataFrame:
    """Load a chronological Elec2 split ('train', 'val', 'stream')."""
    path = feature_store / f"elec2_{split}.parquet"
    if not path.exists():
        df = download_elec2()
        build_chronological_splits(df, feature_store=feature_store)
    return pd.read_parquet(path)


if __name__ == "__main__":
    raw_df = download_elec2()
    build_chronological_splits(raw_df)
