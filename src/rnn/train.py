"""Training routine for the RNN temperature-forecasting models.

Training settings are the professor's: 15 epochs, batch size 64, validation
data supplied during ``fit``, Adam, MSE loss, MAE metric.
"""
from __future__ import annotations

import time
from typing import Dict, Optional

import numpy as np

from src.config import CFG, SEED, set_global_seeds
from src.evaluation.metrics import regression_metrics
from src.preprocessing.rnn_preprocessing import RNNData
from src.rnn.models import build_and_compile

_RNN = CFG["rnn"]


def train_series_model(
    model_type: str,
    data: RNNData,
    epochs: Optional[int] = None,
    batch_size: Optional[int] = None,
    seed: int = SEED,
    verbose: int = 0,
) -> Dict[str, object]:
    """Build, train and evaluate one forecasting model.

    All MAE values are in **normalised** units, the same space used by the
    naive baseline, so the comparison is apples-to-apples.
    """
    epochs = int(_RNN["epochs"] if epochs is None else epochs)
    batch_size = int(_RNN["batch_size"] if batch_size is None else batch_size)

    set_global_seeds(seed)
    model = build_and_compile(model_type, data.window)
    n_parameters = int(model.count_params())

    started = time.perf_counter()
    history = model.fit(
        data.X_train,
        data.y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(data.X_val, data.y_val),
        verbose=verbose,
        shuffle=True,
    )
    training_seconds = time.perf_counter() - started

    pred_train = model.predict(data.X_train, verbose=0).ravel()
    pred_val = model.predict(data.X_val, verbose=0).ravel()
    pred_test = model.predict(data.X_test, verbose=0).ravel()

    hist = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    train_metrics = regression_metrics(data.y_train, pred_train)
    val_metrics = regression_metrics(data.y_val, pred_val)
    test_metrics = regression_metrics(data.y_test, pred_test)

    return {
        "model": model_type,
        "window": int(data.window),
        "n_parameters": n_parameters,
        "epochs": epochs,
        "batch_size": batch_size,
        "training_time_seconds": float(training_seconds),
        "history": hist,
        "final_train_mae": float(hist["mae"][-1]),
        "final_val_mae": float(hist["val_mae"][-1]),
        "train_metrics": train_metrics,
        "val_metrics": val_metrics,
        "test_mae": test_metrics["mae"],
        "test_metrics": test_metrics,
        "predictions_test": pred_test,
        "_model": model,
    }


def reload_mae(model_path, data: RNNData) -> float:
    """Reload a saved model and recompute its test MAE (persistence check)."""
    import keras

    model = keras.models.load_model(model_path)
    pred = model.predict(data.X_test, verbose=0).ravel()
    return float(np.mean(np.abs(pred - data.y_test)))
