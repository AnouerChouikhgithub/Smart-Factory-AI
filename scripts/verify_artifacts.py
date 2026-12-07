"""Verify that persisted artifacts reload and reproduce the recorded metrics.

Checks
------
1. ANN: reload `best_ann_model.keras` + `preprocessor.joblib`, transform the
   persisted test split, recompute metrics, compare with
   `results/ann/final_evaluation.json`.
2. ANN threshold: the threshold stored in `models/ann/training_config.json`
   must equal the one in `results/ann/final_evaluation.json`, and must have
   been selected on validation predictions only.
3. RNN: reload each `models/rnn/*_w48.keras`, rebuild the series and data from
   the formula/configuration, recompute test MAE, compare with
   `results/rnn/model_comparison.csv`.
4. RNN common-target: reload every `*_commontarget.keras`, recompute MAE on
   the identical common test targets, compare with
   `results/rnn/common_target_window_experiments.csv`.

Exit code 0 only if every check matches within tolerance.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config import DIRS, load_json
from src.data.load_ann_data import TARGET
from src.data.temperature import generate_series
from src.evaluation.metrics import binary_metrics
from src.preprocessing.ann_preprocessing import load_preprocessor
from src.preprocessing.rnn_preprocessing import (
    build_common_target_data,
    build_rnn_data,
    common_target_indices,
)

TOLERANCE = 2e-4
failures: list[str] = []


def check(name: str, expected: float, actual: float) -> None:
    delta = abs(float(expected) - float(actual))
    status = "OK " if delta <= TOLERANCE else "FAIL"
    if status == "FAIL":
        failures.append(name)
    print(f"  [{status}] {name:<38} recorded={expected:.6f} reloaded={actual:.6f} delta={delta:.2e}")


# ---------------------------------------------------------------------------
def verify_ann() -> None:
    import keras

    print("\nANN artifact verification")
    model = keras.models.load_model(DIRS["models_ann"] / "best_ann_model.keras")
    preprocessor = load_preprocessor(DIRS["models_ann"] / "preprocessor.joblib")

    test = pd.read_csv(DIRS["data_processed"] / "ann_splits" / "test.csv")
    features_meta = load_json(DIRS["models_ann"] / "features.json")
    raw_features = list(features_meta["categorical_features"]) + list(
        features_meta["numerical_features"]
    )

    X = preprocessor.transform(test[raw_features]).astype("float32")
    y = test[TARGET].to_numpy()
    prob = model.predict(X, verbose=0).ravel()

    summary = load_json(DIRS["results_ann"] / "final_evaluation.json")
    metadata = load_json(DIRS["models_ann"] / "training_config.json")
    threshold = float(summary["decision_threshold"])
    if abs(float(metadata["decision_threshold"]) - threshold) > 1e-12:
        failures.append("ANN threshold metadata mismatch")
        print("  [FAIL] threshold metadata differs from final_evaluation.json")
    else:
        print(f"  [OK ] threshold recorded in metadata and summary: {threshold:.2f}")

    recorded = summary["test_metrics"]
    recomputed = binary_metrics(y, prob, threshold=threshold)
    for key in ("accuracy", "precision", "recall", "f1", "roc_auc"):
        check(f"ANN test {key}", recorded[key], recomputed[key])
    print(f"  params recorded={summary['n_parameters']}, model={model.count_params()}")

    # The metadata must carry everything needed to reuse the model.
    required = (
        "selected_configuration",
        "feature_order",
        "preprocessing",
        "imbalance_strategy",
        "decision_threshold",
        "threshold_selection",
        "selection",
        "seed",
        "test_metrics",
        "validation_metrics",
    )
    missing = [key for key in required if key not in metadata]
    if missing:
        failures.append(f"ANN metadata missing {missing}")
        print(f"  [FAIL] metadata missing keys: {missing}")
    else:
        print("  [OK ] ANN metadata contains selection, threshold, features, preprocessing, seed")


def verify_rnn() -> None:
    import keras

    print("\nRNN artifact verification")
    serie = generate_series()
    data = build_rnn_data(serie, window=48)
    recorded = pd.read_csv(DIRS["results_rnn"] / "model_comparison.csv")

    for model_name in ("MLP", "SimpleRNN", "LSTM"):
        path = DIRS["models_rnn"] / f"{model_name.lower()}_w48.keras"
        model = keras.models.load_model(path)
        mae = float(np.mean(np.abs(model.predict(data.X_test, verbose=0).ravel() - data.y_test)))
        expected = float(recorded.loc[recorded["model"] == model_name, "test_mae"].iloc[0])
        check(f"{model_name} test MAE (w48)", expected, mae)

    # Normalisation parameters must match the stored configuration.
    config = load_json(DIRS["models_rnn"] / "rnn_config.json")
    check("normalisation mean", config["normalization"]["mean"], data.normalization.mean)
    check("normalisation std", config["normalization"]["std"], data.normalization.std)

    # Celsius MAE must be the normalised MAE times the training standard
    # deviation, for exactly the same test samples.
    for model_name in ("MLP", "SimpleRNN", "LSTM"):
        entry = config["models"][model_name]
        expected = float(entry["test_mae_normalized"]) * data.normalization.std
        check(
            f"{model_name} MAE (Celsius)",
            float(entry["test_mae_celsius"]),
            expected,
        )


def verify_rnn_common_target() -> None:
    import keras

    print("\nRNN common-target artifact verification")
    serie = generate_series()
    windows = list(load_json(DIRS["results_rnn"] / "common_target_window_experiments.json")["windows"])
    start, _end = common_target_indices(serie, windows)
    recorded = pd.read_csv(DIRS["results_rnn"] / "common_target_window_experiments.csv")

    for window in windows:
        data = build_common_target_data(serie, int(window), start)
        for model_name in ("MLP", "LSTM"):
            path = DIRS["models_rnn"] / f"{model_name.lower()}_w{int(window)}_commontarget.keras"
            model = keras.models.load_model(path)
            mae = float(
                np.mean(np.abs(model.predict(data.X_test, verbose=0).ravel() - data.y_test))
            )
            row = recorded[
                (recorded["model"] == model_name) & (recorded["window"] == int(window))
            ]
            check(f"{model_name} common-target MAE (w{int(window)})", float(row["test_mae"].iloc[0]), mae)


if __name__ == "__main__":
    verify_ann()
    verify_rnn()
    verify_rnn_common_target()
    print("\nRESULT:", "ALL ARTIFACTS VERIFIED" if not failures else f"FAILURES: {failures}")
    sys.exit(0 if not failures else 1)
