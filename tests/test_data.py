"""DATA tests: dimensions, feature selection, target separation, splits."""
from __future__ import annotations

import numpy as np

from src.config import CFG
from src.data.load_ann_data import TARGET, select_features

EXCLUDED = {"UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF", "Machine failure"}


def test_dataset_dimensions(raw_frame):
    assert raw_frame.shape == (10000, 14)
    assert len(raw_frame) == 10000


def test_expected_columns_present(raw_frame):
    expected = {
        "UDI",
        "Product ID",
        "Type",
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
        "Machine failure",
        "TWF",
        "HDF",
        "PWF",
        "OSF",
        "RNF",
    }
    assert set(raw_frame.columns) == expected


def test_target_binary(raw_frame):
    assert set(raw_frame[TARGET].unique()) == {0, 1}
    # Known AI4I 2020 composition: 339 failures out of 10,000.
    assert int(raw_frame[TARGET].sum()) == 339


def test_feature_selection_excludes_identifiers_and_leakage(raw_frame):
    features = select_features(raw_frame)
    assert set(features).isdisjoint(EXCLUDED)
    assert TARGET not in features
    assert features == (
        CFG["ann"]["categorical_features"] + CFG["ann"]["numerical_features"]
    )


def test_target_separated_from_inputs(prepared):
    """The target must never appear among the design-matrix columns."""
    assert TARGET not in prepared.feature_names
    assert not any(name.startswith("Machine") for name in prepared.feature_names)


def test_split_sizes_and_proportions(splits):
    total = len(splits.train) + len(splits.val) + len(splits.test)
    assert total == 10000
    assert len(splits.train) == 7000
    assert len(splits.val) == 1500
    assert len(splits.test) == 1500


def test_splits_are_disjoint(splits):
    train_udi = set(splits.train["UDI"])
    val_udi = set(splits.val["UDI"])
    test_udi = set(splits.test["UDI"])
    assert not (train_udi & val_udi)
    assert not (train_udi & test_udi)
    assert not (val_udi & test_udi)
    assert len(train_udi | val_udi | test_udi) == 10000


def test_class_distribution_preserved(splits):
    """Stratification keeps the failure rate close to the overall 3.39 %."""
    overall = 339 / 10000
    for frame in (splits.train, splits.val, splits.test):
        rate = float(frame[TARGET].mean())
        assert abs(rate - overall) < 0.005, rate
        assert frame[TARGET].sum() > 0  # every split contains failures


def test_arrays_are_float32_and_aligned(prepared):
    for array in (prepared.X_train, prepared.X_val, prepared.X_test):
        assert array.dtype == np.float32
    for y in (prepared.y_train, prepared.y_val, prepared.y_test):
        assert y.dtype == np.float32
        assert set(np.unique(y)).issubset({0.0, 1.0})
    assert prepared.X_train.shape[0] == prepared.y_train.shape[0]
    assert prepared.X_val.shape[0] == prepared.y_val.shape[0]
    assert prepared.X_test.shape[0] == prepared.y_test.shape[0]
