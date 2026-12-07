"""ANN tests for the corrected validation-only selection and threshold policy."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.ann.experiments import select_best
from src.ann.threshold import candidate_thresholds, optimize_threshold
from src.ann.train import run_experiment
from src.config import CFG, DIRS, load_json


def _table(rows):
    return pd.DataFrame(rows)


def test_selection_uses_validation_f1_not_accuracy():
    """A high-accuracy / low-recall model must not win."""
    table = _table(
        [
            {
                "architecture": "ACCURATE",
                "learning_rate": 0.01,
                "strategy": "none",
                "n_parameters": 100,
                "val_accuracy": 0.990,
                "val_precision": 0.95,
                "val_recall": 0.10,
                "val_f1": 0.18,
                "val_roc_auc": 0.90,
                "best_val_loss": 0.04,
                "epochs_run": 10,
            },
            {
                "architecture": "BALANCED",
                "learning_rate": 0.001,
                "strategy": "none",
                "n_parameters": 500,
                "val_accuracy": 0.960,
                "val_precision": 0.70,
                "val_recall": 0.65,
                "val_f1": 0.67,
                "val_roc_auc": 0.95,
                "best_val_loss": 0.08,
                "epochs_run": 10,
            },
        ]
    )
    best = select_best(table)
    assert best["architecture"] == "BALANCED"
    assert best["val_f1"] == pytest.approx(0.67)
    # The accuracy-leading model is still reported for the comparison.
    assert best["accuracy_leading"]["architecture"] == "ACCURATE"
    assert best["accuracy_leading"]["val_accuracy"] == pytest.approx(0.99)
    assert "val_f1" in best["selection_basis"]


def test_selection_tie_break_prefers_recall_then_simple_model():
    base = {
        "learning_rate": 0.01,
        "strategy": "none",
        "val_accuracy": 0.97,
        "val_precision": 0.7,
        "val_f1": 0.60,
        "val_roc_auc": 0.96,
        "best_val_loss": 0.06,
        "epochs_run": 5,
    }
    table = _table(
        [
            {**base, "architecture": "LOW_RECALL", "n_parameters": 100, "val_recall": 0.40},
            {**base, "architecture": "HIGH_RECALL", "n_parameters": 900, "val_recall": 0.70},
        ]
    )
    assert select_best(table)["architecture"] == "HIGH_RECALL"

    table["val_recall"] = 0.6
    table.loc[table["architecture"] == "LOW_RECALL", "n_parameters"] = 50
    # Same F1/recall/accuracy/loss -> fewest parameters wins.
    assert select_best(table)["architecture"] == "LOW_RECALL"


def test_threshold_candidates_include_conventional_point():
    grid = candidate_thresholds()
    assert 0.5 in set(np.round(grid, 4))
    assert grid.min() >= 0.0 and grid.max() <= 1.0
    assert np.all(np.diff(grid) > 0)


def test_threshold_optimisation_maximises_validation_f1():
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.10, 0.60, 0.55, 0.90])
    result = optimize_threshold(y_true, y_prob)
    # At 0.5: preds 0,1,1,1 -> tp 2, fp 1 -> F1 0.8; above 0.6 recall drops.
    assert result["selected_threshold"] == pytest.approx(0.5)
    assert result["validation_metrics_at_selected_threshold"]["f1"] == pytest.approx(0.8)
    assert result["validation_metrics_at_selected_threshold"]["recall"] == pytest.approx(1.0)
    assert result["search_space"]["n_validation_samples"] == 4
    assert result["search_space"]["n_validation_failures"] == 2


def test_threshold_choice_is_a_function_of_validation_data_only():
    rng = np.random.default_rng(0)
    y_val = rng.integers(0, 2, 400)
    prob_val = np.clip(0.3 * y_val + rng.normal(0.4, 0.18, 400), 0, 1)
    first = optimize_threshold(y_val, prob_val)
    # Different "test" data cannot exist here: the API only accepts validation
    # arrays, and an identical call must give an identical operating point.
    second = optimize_threshold(y_val, prob_val)
    assert first["selected_threshold"] == second["selected_threshold"]
    ranked = sorted(first["candidates"], key=lambda r: -r["f1"])
    assert first["selected_threshold"] == pytest.approx(ranked[0]["threshold"])


def test_development_experiment_does_not_touch_test(prepared):
    """Phase 1 candidates expose no test metric at all."""
    record = run_experiment(
        prepared,
        architecture="SMALL",
        learning_rate=0.01,
        strategy="none",
        max_epochs=2,
        calculate_test=False,
    )
    assert "test_metrics" not in record
    assert "_prob_test" not in record
    assert "val_metrics" in record


def test_oversampling_never_touches_validation_or_test(prepared, monkeypatch):
    """The strategy arrays must be built from the training split only."""
    from src.ann import train as train_module

    seen = {}
    original = train_module.class_weight_mapping

    def spy(y):
        seen["y"] = np.asarray(y).copy()
        return original(y)

    monkeypatch.setattr(train_module, "class_weight_mapping", spy)
    train_module._strategy_arrays(prepared, "class_weight", seed=42)
    assert np.array_equal(seen["y"], prepared.y_train)
    assert len(seen["y"]) == len(prepared.y_train)

    X_res, y_res, _weights, meta = train_module._strategy_arrays(
        prepared, "random_oversampling", seed=42
    )
    assert len(X_res) == meta["train_distribution_after"]["n"]
    assert len(X_res) > len(prepared.X_train)

    # Every resampled row must be an original TRAINING row: no validation or
    # test sample can enter the resampled training set.
    train_rows = {tuple(np.round(row, 6)) for row in prepared.X_train}
    for row in X_res:
        assert tuple(np.round(row, 6)) in train_rows
    # Validation / test arrays are untouched by construction.
    assert prepared.X_val.shape == (1500, prepared.input_dim)
    assert prepared.X_test.shape == (1500, prepared.input_dim)


@pytest.mark.skipif(
    not (DIRS["models_ann"] / "training_config.json").exists(),
    reason="ANN pipeline artifacts not produced yet",
)
def test_persisted_ann_metadata_is_complete_and_threshold_is_validation_based():
    metadata = load_json(DIRS["models_ann"] / "training_config.json")
    for key in (
        "feature_order",
        "preprocessing",
        "imbalance_strategy",
        "decision_threshold",
        "threshold_selection",
        "selection",
        "seed",
        "test_metrics",
        "validation_metrics",
    ):
        assert key in metadata, key
    assert metadata["threshold_selection"]["test_set_used"] is False
    assert metadata["selection"]["test_set_used_for_selection"] is False
    assert 0.0 < float(metadata["decision_threshold"]) < 1.0
    assert metadata["preprocessing"]["fitted_on"] == "training split only"


@pytest.mark.skipif(
    not (DIRS["results_ann"] / "ann_experiments.csv").exists(),
    reason="ANN development table not produced yet",
)
def test_development_table_has_no_test_columns():
    table = pd.read_csv(DIRS["results_ann"] / "ann_experiments.csv")
    assert len(table) == 9
    assert not any(column.startswith("test_") for column in table.columns)
    for column in ("val_accuracy", "val_precision", "val_recall", "val_f1"):
        assert column in table.columns


@pytest.mark.skipif(
    not (DIRS["models_ann"] / "features.json").exists(),
    reason="ANN features metadata not produced yet",
)
def test_feature_order_matches_saved_preprocessor():
    from src.ann.evaluate import load_saved_preprocessor

    features = load_json(DIRS["models_ann"] / "features.json")
    preprocessor = load_saved_preprocessor()
    expected = [str(n) for n in preprocessor.get_feature_names_out()]
    assert features["feature_order"] == expected
    assert features["features"] == expected
    assert features["raw_input_columns"] == (
        list(CFG["ann"]["categorical_features"]) + list(CFG["ann"]["numerical_features"])
    )
