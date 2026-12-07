"""PREPROCESSING tests: cleaning, encoding, scaling, no fitting on val/test."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import CFG, SEED
from src.data.load_ann_data import TARGET, select_features
from src.preprocessing.ann_preprocessing import (
    NUMERICAL,
    build_preprocessor,
    class_weight_mapping,
    clean_dataset,
    distribution,
    random_oversample,
    split_dataset,
)

NUMERICAL_OFFSET = len(CFG["ann"]["categorical_features"])


def test_cleaning_is_verified_noop(raw_frame):
    cleaned, report = clean_dataset(raw_frame)
    assert report["missing_values_found"] == 0
    assert report["missing_values_remaining"] == 0
    assert report["duplicates_removed"] == 0
    assert len(cleaned) == len(raw_frame)


def test_missing_values_are_imputed():
    frame = pd.DataFrame(
        {
            "UDI": [1, 2, 3],
            "Product ID": ["A", "B", "C"],
            "Type": ["L", None, "H"],
            "Air temperature [K]": [298.0, np.nan, 300.0],
            "Process temperature [K]": [308.0, 309.0, 310.0],
            "Rotational speed [rpm]": [1500, 1400, 1300],
            "Torque [Nm]": [40.0, 42.0, 44.0],
            "Tool wear [min]": [0, 10, 20],
            TARGET: [0, 1, 0],
        }
    )
    cleaned, report = clean_dataset(frame)
    assert report["missing_values_found"] == 2
    assert report["missing_values_remaining"] == 0
    assert cleaned["Type"].isna().sum() == 0
    assert cleaned["Air temperature [K]"].isna().sum() == 0


def test_duplicates_are_removed(raw_frame):
    duplicated = pd.concat([raw_frame.head(5), raw_frame.head(5)], ignore_index=True)
    cleaned, report = clean_dataset(duplicated)
    assert report["duplicates_removed"] == 5
    assert len(cleaned) == 5


def test_encoder_produces_one_hot_columns(raw_frame):
    preprocessor = build_preprocessor()
    features = select_features(raw_frame)
    preprocessor.fit(raw_frame[features])
    names = list(preprocessor.get_feature_names_out())
    type_columns = [n for n in names if n.startswith("Type_")]
    assert sorted(type_columns) == ["Type_H", "Type_L", "Type_M"]
    assert len(names) == 3 + len(NUMERICAL)


def test_encoder_handles_unseen_category(raw_frame):
    preprocessor = build_preprocessor()
    features = select_features(raw_frame)
    preprocessor.fit(raw_frame[features])
    unseen = pd.DataFrame(
        [
            {
                "Type": "Z",
                "Air temperature [K]": 298.0,
                "Process temperature [K]": 308.0,
                "Rotational speed [rpm]": 1500,
                "Torque [Nm]": 40.0,
                "Tool wear [min]": 10,
            }
        ]
    )
    encoded = preprocessor.transform(unseen[features])
    assert encoded.shape[0] == 1
    assert np.allclose(encoded[0, :3], 0.0)  # all one-hot columns silent


def test_scaler_fitted_on_training_only(raw_frame):
    """Train statistics, not dataset statistics, must be used."""
    frame = raw_frame
    splits = split_dataset(frame, seed=SEED)
    preprocessor = build_preprocessor()
    features = select_features(splits.train)
    preprocessor.fit(splits.train[features])

    scaler = preprocessor.named_transformers_["numerical"]
    train_means = splits.train[NUMERICAL].mean().to_numpy()
    full_means = frame[NUMERICAL].mean().to_numpy()
    assert np.allclose(scaler.mean_, train_means)
    # The two differ in the raw data, so the assertion above is meaningful.
    assert not np.allclose(train_means, full_means)


def test_transformed_train_is_standardised(splits):
    preprocessor = build_preprocessor()
    features = select_features(splits.train)
    # One-hot columns come first, then the standardised numerical block.
    X_train = preprocessor.fit_transform(splits.train[features])[:, -len(NUMERICAL):]
    assert np.allclose(X_train.mean(axis=0), 0.0, atol=1e-5)
    assert np.allclose(X_train.std(axis=0), 1.0, atol=1e-5)


def test_validation_and_test_are_only_transformed(splits):
    """Validation/test must be projected with the TRAIN parameters.

    Reproducing the transform by hand with ``scaler.mean_`` / ``scaler.scale_``
    (both estimated on the training split) must match ``transform`` exactly.
    """
    preprocessor = build_preprocessor()
    features = select_features(splits.train)
    preprocessor.fit(splits.train[features])
    scaler = preprocessor.named_transformers_["numerical"]

    for frame in (splits.val, splits.test):
        produced = preprocessor.transform(frame[features])[:, -len(NUMERICAL):]
        manual = (frame[NUMERICAL].to_numpy() - scaler.mean_) / scaler.scale_
        assert np.allclose(produced, manual, atol=1e-6)

    # And the stored parameters are the training ones, not the dataset ones.
    assert np.allclose(scaler.mean_, splits.train[NUMERICAL].mean().to_numpy())
    assert not np.allclose(scaler.mean_, splits.val[NUMERICAL].mean().to_numpy())


def test_random_oversampling_balances_training_only():
    X = np.arange(20, dtype=np.float32).reshape(10, 2)
    y = np.array([0] * 8 + [1] * 2, dtype=np.float32)
    X_res, y_res = random_oversample(X, y)
    assert distribution(y_res)["counts"]["0"] == distribution(y_res)["counts"]["1"]
    assert len(X_res) == 16
    # Original arrays are untouched.
    assert len(X) == 10 and int(y.sum()) == 2


def test_class_weight_mapping_inversely_proportional():
    y = np.array([0] * 90 + [1] * 10, dtype=np.float32)
    weights = class_weight_mapping(y)
    # sklearn "balanced": n_samples / (n_classes * class_count)
    assert weights[0] == pytest.approx(100 / (2 * 90))
    assert weights[1] == pytest.approx(100 / (2 * 10))
    assert weights[1] > weights[0] > 0
