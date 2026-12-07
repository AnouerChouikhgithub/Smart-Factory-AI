"""Acquisition of the AI4I 2020 Predictive Maintenance dataset.

Official source (UCI Machine Learning Repository, dataset ID 601):
https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset

The genuine CSV is downloaded and kept unmodified under ``data/raw/``.
"""
from __future__ import annotations

import io
import zipfile
from typing import Optional
from urllib.request import urlopen

import pandas as pd

from src.config import CFG, resolve

TARGET = CFG["ann"]["target"]


def download_dataset(force: bool = False) -> "pd.DataFrame":
    """Download the official archive (if needed) and load the raw CSV.

    Parameters
    ----------
    force
        Re-download even when the CSV already exists.

    Returns
    -------
    pandas.DataFrame
        The untouched raw dataset (10,000 rows, 14 columns).
    """
    csv_path = resolve(CFG["data"]["ann_raw"])
    archive_path = resolve(CFG["data"]["ann_archive"])
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    if csv_path.exists() and not force:
        return pd.read_csv(csv_path)

    url = CFG["data"]["ann_url"]
    with urlopen(url, timeout=120) as response:  # noqa: S310 - trusted UCI URL
        payload = response.read()

    archive_path.write_bytes(payload)
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        members = [m for m in archive.namelist() if m.lower().endswith(".csv")]
        if not members:
            raise RuntimeError("The downloaded archive contains no CSV file.")
        with archive.open(members[0]) as handle:
            csv_path.write_bytes(handle.read())

    return pd.read_csv(csv_path)


def load_raw_data(path: Optional[str] = None) -> "pd.DataFrame":
    """Load the raw CSV from disk, downloading it first if necessary."""
    if path is None:
        return download_dataset()
    frame = pd.read_csv(resolve(path))
    return frame


def dataset_overview(frame: "pd.DataFrame") -> dict:
    """Return a compact factual overview of the raw dataset."""
    return {
        "source": CFG["data"]["ann_source"],
        "url": CFG["data"]["ann_url"],
        "n_samples": int(len(frame)),
        "n_columns": int(frame.shape[1]),
        "columns": list(frame.columns),
        "dtypes": {col: str(dtype) for col, dtype in frame.dtypes.items()},
        "missing_values": {c: int(v) for c, v in frame.isna().sum().items()},
        "duplicated_rows": int(frame.duplicated().sum()),
        "target": TARGET,
        "target_distribution": {
            str(k): int(v) for k, v in frame[TARGET].value_counts().sort_index().items()
        },
        "feature_columns": select_features(frame),
    }


def select_features(frame: "pd.DataFrame") -> list:
    """Return the documented predictive feature list.

    Excluded and why:
    * ``UDI``  - row identifier, carries no physical meaning.
    * ``Product ID`` - serial identifier, high cardinality, no physical meaning.
    * ``TWF/HDF/PWF/OSF/RNF`` - failure-mode labels that directly encode
      whether and why a failure happened -> target leakage.
    * ``Machine failure`` - the target itself.
    """
    excluded = set(CFG["ann"]["excluded_columns"]) | {TARGET}
    categorical = CFG["ann"]["categorical_features"]
    numerical = CFG["ann"]["numerical_features"]
    features = categorical + numerical

    missing = [c for c in features if c not in frame.columns]
    if missing:
        raise KeyError(f"Configured features not found in dataset: {missing}")
    leaked = [c for c in features if c in excluded]
    if leaked:
        raise ValueError(f"Configured features leak target information: {leaked}")
    return features
