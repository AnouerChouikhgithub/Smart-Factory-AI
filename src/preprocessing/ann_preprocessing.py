"""Preprocessing pipeline for the ANN predictive-maintenance task.

Rules enforced here (academic integrity):
* the 70 / 15 / 15 split is **stratified** on the target;
* the encoder and the scaler are fitted on the **training split only**;
* resampling is applied to the **training split only**.

Split procedure: first a stratified 70/30 cut, then a stratified 50/50 cut of
the remaining 30 %. That yields exactly 70 % / 15 % / 15 %.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight

from src.config import CFG, SEED
from src.data.load_ann_data import TARGET, select_features

_ANN = CFG["ann"]
CATEGORICAL: List[str] = list(_ANN["categorical_features"])
NUMERICAL: List[str] = list(_ANN["numerical_features"])


@dataclass
class Splits:
    """Raw (unencoded) splits."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame

    def summary(self) -> Dict[str, object]:
        def dist(frame: pd.DataFrame) -> Dict[str, int]:
            counts = frame[TARGET].value_counts().sort_index()
            return {str(k): int(v) for k, v in counts.items()}

        return {
            "train": {"n": int(len(self.train)), "failures": dist(self.train)},
            "validation": {"n": int(len(self.val)), "failures": dist(self.val)},
            "test": {"n": int(len(self.test)), "failures": dist(self.test)},
        }


@dataclass
class PreparedData:
    """Encoded, scaled arrays ready for Keras."""

    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    feature_names: List[str]
    preprocessor: ColumnTransformer
    splits: Splits = field(repr=False, default=None)  # type: ignore[assignment]

    @property
    def input_dim(self) -> int:
        return int(self.X_train.shape[1])

    def describe(self) -> Dict[str, object]:
        return {
            "input_dim": self.input_dim,
            "feature_names": self.feature_names,
            "shapes": {
                "train": list(self.X_train.shape),
                "validation": list(self.X_val.shape),
                "test": list(self.X_test.shape),
            },
            "positive_rate": {
                "train": float(self.y_train.mean()),
                "validation": float(self.y_val.mean()),
                "test": float(self.y_test.mean()),
            },
        }


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------
def clean_dataset(frame: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Drop exact duplicates and report missing values.

    The genuine AI4I dataset contains no missing values and no duplicates, so
    this step is a verified no-op; the counts are recorded in the metadata.
    """
    n_before = len(frame)
    missing_before = int(frame.isna().sum().sum())
    cleaned = frame.copy()

    # Duplicate handling: drop exact duplicates except the UDI identifier
    # (UDI is unique by construction, hence excluded from the comparison).
    subset = [c for c in cleaned.columns if c != "UDI"]
    n_duplicates = int(cleaned.duplicated(subset=subset).sum())
    cleaned = cleaned.drop_duplicates(subset=subset, keep="first").reset_index(drop=True)

    # Missing-value handling: numeric -> median, categorical -> mode.
    if cleaned.isna().any().any():
        for column in CATEGORICAL:
            if cleaned[column].isna().any():
                cleaned[column] = cleaned[column].fillna(cleaned[column].mode()[0])
        for column in NUMERICAL:
            if cleaned[column].isna().any():
                cleaned[column] = cleaned[column].fillna(cleaned[column].median())

    report = {
        "rows_before": n_before,
        "rows_after": int(len(cleaned)),
        "duplicates_removed": n_duplicates,
        "missing_values_found": missing_before,
        "missing_values_remaining": int(cleaned.isna().sum().sum()),
    }
    return cleaned, report


# ---------------------------------------------------------------------------
# Splitting
# ---------------------------------------------------------------------------
def split_dataset(frame: pd.DataFrame, seed: int = SEED) -> Splits:
    """Stratified 70 % / 15 % / 15 % train / validation / test split."""
    test_size = float(_ANN["test_size"])
    val_size = float(_ANN["val_size"])

    train_frame, rest = train_test_split(
        frame,
        test_size=test_size + val_size,
        stratify=frame[TARGET],
        random_state=seed,
        shuffle=True,
    )
    # ``rest`` is (test_size + val_size); split it evenly -> 15 % / 15 %.
    relative_val = val_size / (test_size + val_size)
    val_frame, test_frame = train_test_split(
        rest,
        test_size=1.0 - relative_val,
        stratify=rest[TARGET],
        random_state=seed,
        shuffle=True,
    )
    return Splits(
        train=train_frame.reset_index(drop=True),
        val=val_frame.reset_index(drop=True),
        test=test_frame.reset_index(drop=True),
    )


# ---------------------------------------------------------------------------
# Encoder + scaler (fitted on training data only)
# ---------------------------------------------------------------------------
def build_preprocessor() -> ColumnTransformer:
    """One-hot encoding for ``Type`` + standardisation for the sensors."""
    return ColumnTransformer(
        transformers=[
            (
                "categorical",
                Pipeline(
                    [
                        (
                            "onehot",
                            OneHotEncoder(
                                handle_unknown="ignore",
                                sparse_output=False,
                                dtype=np.float32,
                            ),
                        )
                    ]
                ),
                CATEGORICAL,
            ),
            ("numerical", StandardScaler(), NUMERICAL),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def prepare(splits: Splits) -> PreparedData:
    """Fit the preprocessor on the training split and transform all splits."""
    preprocessor = build_preprocessor()
    features = select_features(splits.train)

    X_train = preprocessor.fit_transform(splits.train[features]).astype(np.float32)
    X_val = preprocessor.transform(splits.val[features]).astype(np.float32)
    X_test = preprocessor.transform(splits.test[features]).astype(np.float32)

    y_train = splits.train[TARGET].to_numpy(dtype=np.float32)
    y_val = splits.val[TARGET].to_numpy(dtype=np.float32)
    y_test = splits.test[TARGET].to_numpy(dtype=np.float32)

    feature_names = [str(n) for n in preprocessor.get_feature_names_out()]

    return PreparedData(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        feature_names=feature_names,
        preprocessor=preprocessor,
        splits=splits,
    )


# ---------------------------------------------------------------------------
# Class imbalance strategies (training split only)
# ---------------------------------------------------------------------------
def class_weight_mapping(y_train: np.ndarray) -> Dict[int, float]:
    """Balanced class weights computed from the training labels."""
    classes = np.unique(y_train)
    weights = compute_class_weight(
        class_weight="balanced", classes=classes, y=y_train.astype(int)
    )
    return {int(c): float(w) for c, w in zip(classes, weights)}


def random_oversample(
    X: np.ndarray, y: np.ndarray, seed: int = SEED
) -> Tuple[np.ndarray, np.ndarray]:
    """Randomly duplicate minority samples - TRAINING DATA ONLY."""
    from imblearn.over_sampling import RandomOverSampler

    sampler = RandomOverSampler(random_state=seed)
    X_res, y_res = sampler.fit_resample(X, y)
    return np.asarray(X_res, dtype=np.float32), np.asarray(y_res, dtype=np.float32)


def distribution(y: np.ndarray) -> Dict[str, object]:
    """Class distribution helper used by tests and reports."""
    values, counts = np.unique(y, return_counts=True)
    total = int(counts.sum())
    return {
        "counts": {str(int(v)): int(c) for v, c in zip(values, counts)},
        "ratios": {str(int(v)): float(c / total) for v, c in zip(values, counts)},
        "n": total,
    }


# ---------------------------------------------------------------------------
# Artifact persistence
# ---------------------------------------------------------------------------
def save_preprocessor(preprocessor: ColumnTransformer, destination) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, destination)


def load_preprocessor(source) -> ColumnTransformer:
    return joblib.load(source)


def save_splits(splits: Splits, directory) -> None:
    """Persist the exact split membership for full reproducibility."""
    directory.mkdir(parents=True, exist_ok=True)
    for name, frame in (("train", splits.train), ("val", splits.val), ("test", splits.test)):
        columns = [c for c in ["UDI", TARGET] + select_features(frame) if c in frame.columns]
        frame[columns].to_csv(directory / f"{name}.csv", index=False)
