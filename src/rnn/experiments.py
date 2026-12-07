"""RNN experiment orchestration.

* ``run_model_comparison``   - naive baseline + MLP + SimpleRNN + LSTM at
  FENETRE = 48, exactly the table requested in the subject.
* ``run_window_experiments`` - MLP and LSTM at FENETRE = 6, 48 and 144.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src.config import CFG, DIRS, SEED, save_json
from src.evaluation.plots import (
    plot_actual_vs_predicted,
    plot_error_distribution,
    plot_model_comparison,
    plot_rnn_training_curves,
    plot_scaled_comparison,
    plot_scatter_identity,
    plot_temperature_series,
    plot_window_experiments,
)
from src.preprocessing.rnn_preprocessing import (
    RNNData,
    build_rnn_data,
    describe_windowing,
    naive_forecast_mae,
)
from src.rnn.train import train_series_model

_RNN = CFG["rnn"]


def _split_indices(data: RNNData) -> Dict[str, tuple]:
    n_train, n_val = len(data.raw_train), len(data.raw_val)
    return {
        "train": (0, n_train),
        "validation": (n_train, n_train + n_val),
        "test": (n_train + n_val, n_train + n_val + len(data.raw_test)),
    }


def _celsius(mae_normalised: float, data: RNNData) -> float:
    """Convert a normalised MAE to degrees Celsius."""
    return float(mae_normalised * data.normalization.std)


def run_model_comparison(
    data: RNNData, seed: int = SEED, save_models: bool = True
) -> pd.DataFrame:
    """Execute naive + 3 neural models at the default window and persist it."""
    out_dir = DIRS["results_rnn"]
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir = DIRS["models_rnn"]
    model_dir.mkdir(parents=True, exist_ok=True)

    mae_naive = naive_forecast_mae(data.X_test, data.y_test)

    rows: List[Dict[str, object]] = [
        {
            "model": "Naive",
            "parameters": "-",
            "test_mae": mae_naive,
            "test_mae_celsius": _celsius(mae_naive, data),
            "test_rmse": float(np.sqrt(np.mean((data.X_test[:, -1, 0] - data.y_test) ** 2))),
            "train_mae": float(np.mean(np.abs(data.X_train[:, -1, 0] - data.y_train))),
            "val_mae": float(np.mean(np.abs(data.X_val[:, -1, 0] - data.y_val))),
            "training_time_seconds": 0.0,
            "epochs": 0,
        }
    ]

    records: Dict[str, Dict[str, object]] = {}
    predictions: Dict[str, np.ndarray] = {
        "Naive": data.X_test[:, -1, 0].copy()
    }

    for model_type in ("MLP", "SimpleRNN", "LSTM"):
        record = train_series_model(model_type, data, seed=seed)
        records[model_type] = record
        predictions[model_type] = record["predictions_test"]

        rows.append(
            {
                "model": model_type,
                "parameters": int(record["n_parameters"]),
                "test_mae": float(record["test_mae"]),
                "test_mae_celsius": _celsius(record["test_mae"], data),
                "test_rmse": float(record["test_metrics"]["rmse"]),
                "train_mae": float(record["train_metrics"]["mae"]),
                "val_mae": float(record["val_metrics"]["mae"]),
                "training_time_seconds": round(float(record["training_time_seconds"]), 2),
                "epochs": int(record["epochs"]),
            }
        )

        plot_rnn_training_curves(
            record["history"],
            f"{model_type} (window={data.window}) - train/validation MSE",
            f"03_training_curves_{model_type}.png",
        )

        # Convert predictions back to Celsius for readable plots.
        y_true_c = data.normalization.inverse(data.y_test)
        y_pred_c = data.normalization.inverse(record["predictions_test"])
        plot_actual_vs_predicted(
            y_true_c,
            y_pred_c,
            f"{model_type}: actual vs predicted (test set, window={data.window})",
            f"04_actual_vs_predicted_{model_type}.png",
        )
        plot_scatter_identity(
            y_true_c,
            y_pred_c,
            f"{model_type}: predicted vs actual density",
            f"04b_scatter_{model_type}.png",
        )

        if save_models:
            model_path = model_dir / f"{model_type.lower()}_w{data.window}.keras"
            record["_model"].save(model_path)

    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "model_comparison.csv", index=False)

    # ---- figures --------------------------------------------------------
    plot_temperature_series(np.concatenate([data.raw_train, data.raw_val, data.raw_test]),
                            _split_indices(data))
    plot_model_comparison(table)
    plot_scaled_comparison(
        table[["model", "parameters", "test_mae"]].assign(
            test_mae=table["test_mae"].round(4)
        ),
        "08_comparison_table.png",
    )
    plot_error_distribution(
        {
            name: np.asarray(pred) - data.y_test
            for name, pred in predictions.items()
        }
    )

    # ---- persistence ----------------------------------------------------
    save_json(
        {
            "window": data.window,
            "normalization": {
                "mean": data.normalization.mean,
                "std": data.normalization.std,
                "fitted_on": "training split only",
            },
            "naive_test_mae": mae_naive,
            "models": {
                name: {
                    "parameters": int(rec["n_parameters"]),
                    "test_mae": float(rec["test_mae"]),
                    "path": str((model_dir / f"{name.lower()}_w{data.window}.keras").name),
                }
                for name, rec in records.items()
            },
            "seeds": {"global": seed},
            "windowing": describe_windowing(data),
        },
        model_dir / "rnn_config.json",
    )

    save_json(
        {
            "comparison": table.to_dict(orient="records"),
            "histories": {name: rec["history"] for name, rec in records.items()},
            "confusion_free_task": "regression - MAE is the primary metric",
        },
        out_dir / "model_comparison.json",
    )

    return table


def run_window_experiments(
    serie: np.ndarray,
    windows: Optional[List[int]] = None,
    seed: int = SEED,
) -> pd.DataFrame:
    """Evaluate MLP and LSTM for every prescribed window size."""
    windows = list(_RNN["window_sizes"] if windows is None else windows)
    out_dir = DIRS["results_rnn"]
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, object]] = []
    details: Dict[str, Dict[str, object]] = {}

    for window in windows:
        data = build_rnn_data(serie, window=int(window))
        mae_naive = naive_forecast_mae(data.X_test, data.y_test)
        rows.append(
            {
                "window": int(window),
                "history_hours": round(window * int(_RNN["sampling_minutes"]) / 60, 2),
                "model": "Naive",
                "parameters": "-",
                "test_mae": mae_naive,
                "test_mae_celsius": _celsius(mae_naive, data),
                "training_time_seconds": 0.0,
            }
        )
        details[f"naive_w{window}"] = {"test_mae": mae_naive}

        for model_type in ("MLP", "LSTM"):
            record = train_series_model(model_type, data, seed=seed)
            rows.append(
                {
                    "window": int(window),
                    "history_hours": round(window * int(_RNN["sampling_minutes"]) / 60, 2),
                    "model": model_type,
                    "parameters": int(record["n_parameters"]),
                    "test_mae": float(record["test_mae"]),
                    "test_mae_celsius": _celsius(record["test_mae"], data),
                    "training_time_seconds": round(float(record["training_time_seconds"]), 2),
                }
            )
            details[f"{model_type}_w{window}"] = {
                "test_mae": float(record["test_mae"]),
                "parameters": int(record["n_parameters"]),
            }

            y_true_c = data.normalization.inverse(data.y_test)
            y_pred_c = data.normalization.inverse(record["predictions_test"])
            plot_actual_vs_predicted(
                y_true_c,
                y_pred_c,
                f"{model_type}: actual vs predicted (window={window}, "
                f"{window * 10 // 60} h history)",
                f"05_window{window}_{model_type}.png",
            )
            record["_model"].save(
                DIRS["models_rnn"] / f"{model_type.lower()}_w{window}.keras"
            )

    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "window_experiments.csv", index=False)

    neural = table[table["model"] != "Naive"]
    plot_window_experiments(neural)

    save_json(
        {
            "windows": windows,
            "results": details,
            "table": table.to_dict(orient="records"),
            "note": (
                "Chronological splitting and training-only normalisation are "
                "unchanged across window sizes; only FENETRE varies."
            ),
        },
        out_dir / "window_experiments.json",
    )
    return table
