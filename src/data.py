"""Data download, loading, validation and deterministic cleaning.

Only rule-based cleaning that learns nothing from the data happens here; anything that
is *learned* (imputation values, scaling, encodings, resampling) lives inside the
scikit-learn Pipeline so it is fitted on training folds only.
"""
from __future__ import annotations

import argparse
import hashlib
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from mltoolkit.utils import ensure_dir, get_logger

log = get_logger(config.PROJECT_NAME)

EXPECTED_COLUMNS = [config.ID_COLUMN, *config.NUMERIC_FEATURES, *config.CATEGORICAL_FEATURES, config.TARGET]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(force: bool = False) -> Path:
    """Fetch the IBM Telco churn CSV (public sample dataset) and verify its checksum."""
    path = config.RAW_DATA
    if path.is_file() and not force:
        log.info("Data already present at %s", path)
        return path
    ensure_dir(path.parent)
    log.info("Downloading %s", config.DATA_URL)
    try:
        urllib.request.urlretrieve(config.DATA_URL, path)
    except Exception as exc:
        raise RuntimeError(f"Download failed ({exc}). Download the file manually from {config.DATA_URL} "
                           f"and save it as {path}.") from exc
    digest = sha256(path)
    if digest != config.DATA_SHA256:
        log.warning("Checksum differs from the version used in the README (%s); results may differ.", digest)
    return path


def load_raw(path: str | Path = config.RAW_DATA) -> pd.DataFrame:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found at {path}. Run `python -m src.data --download` first.")
    df = pd.read_csv(path)
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset at {path} is missing expected columns: {missing}")
    if df.empty:
        raise ValueError(f"Dataset at {path} is empty.")
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Deterministic fixes that do not depend on the training data.

    * TotalCharges is stored as text; 11 brand-new customers (tenure 0) have a blank value.
      They have not been billed yet, so their total charges are 0 by definition.
    * Any other unparseable TotalCharges stays NaN and is imputed inside the pipeline.
    """
    df = df.copy()
    total = pd.to_numeric(df["TotalCharges"].astype(str).str.strip().replace("", np.nan), errors="coerce")
    total = total.mask(total.isna() & (df["tenure"] == 0), 0.0)
    df["TotalCharges"] = total
    for col in config.CATEGORICAL_FEATURES:
        df[col] = df[col].astype("string").str.strip().astype(object)
    df[config.TARGET] = df[config.TARGET].map({"Yes": 1, "No": 0})
    if df[config.TARGET].isna().any():
        raise ValueError("Target column contains values other than 'Yes'/'No'.")
    dup = df.duplicated(subset=[config.ID_COLUMN]).sum()
    if dup:
        log.warning("Dropping %d duplicated customer IDs", dup)
        df = df.drop_duplicates(subset=[config.ID_COLUMN])
    return df


def load_dataset(path: str | Path = config.RAW_DATA) -> tuple[pd.DataFrame, pd.Series]:
    """Return raw feature frame X (model inputs only) and binary target y."""
    df = clean(load_raw(path))
    X = df[config.NUMERIC_FEATURES + config.CATEGORICAL_FEATURES].reset_index(drop=True)
    y = df[config.TARGET].astype(int).reset_index(drop=True)
    return X, y


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download / inspect the churn dataset.")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.download:
        download(force=args.force)
    X, y = load_dataset()
    print(f"{len(X):,} rows, {X.shape[1]} features, churn rate {y.mean():.4f}")
