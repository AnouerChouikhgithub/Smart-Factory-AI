"""Training routine for a single ANN experiment.

Determinism: the global seed is re-applied before every model build, so two
runs of the same configuration start from identical initial weights.
"""
from __future__ import annotations

import time
from typing import Dict, Optional, Tuple

import keras
import numpy as np

from src.ann.models import build_and_compile
from src.config import CFG, SEED, set_global_seeds
from src.evaluation.metrics import binary_metrics
from src.preprocessing.ann_preprocessing import (
    PreparedData,
    class_weight_mapping,
    distribution,
    random_oversample,
)

_ANN = CFG["ann"]


def _early_stopping() -> keras.callbacks.EarlyStopping:
    return keras.callbacks.EarlyStopping(
        monitor=_ANN["early_stopping_monitor"],
        patience=int(_ANN["early_stopping_patience"]),
        min_delta=float(_ANN["early_stopping_min_delta"]),
        restore_best_weights=bool(_ANN["restore_best_weights"]),
        verbose=0,
    )


def _strategy_arrays(
    prepared: PreparedData, strategy: str, seed: int
) -> Tuple[np.ndarray, np.ndarray, Optional[Dict[int, float]], Dict[str, object]]:
    """Return training arrays/weights for an imbalance strategy."""
    X, y = prepared.X_train, prepared.y_train
    before = distribution(y)

    if strategy == "none":
        return X, y, None, {
            "strategy": strategy,
            "class_weight": None,
            "train_distribution_before": before,
            "train_distribution_after": before,
        }

    if strategy == "class_weight":
        weights = class_weight_mapping(y)
        return X, y, weights, {
            "strategy": strategy,
            "class_weight": weights,
            "train_distribution_before": before,
            "train_distribution_after": before,
        }

    if strategy == "random_oversampling":
        X_res, y_res = random_oversample(X, y, seed=seed)
        return X_res, y_res, None, {
            "strategy": strategy,
            "class_weight": None,
            "train_distribution_before": before,
            "train_distribution_after": distribution(y_res),
        }

    raise ValueError(f"Unknown imbalance strategy: {strategy}")


def run_experiment(
    prepared: PreparedData,
    architecture: str,
    learning_rate: float,
    strategy: str = "none",
    max_epochs: Optional[int] = None,
    batch_size: Optional[int] = None,
    seed: int = SEED,
    verbose: int = 0,
    calculate_test: bool = False,
) -> Dict[str, object]:
    """Train one ANN configuration and return its full record.

    ``calculate_test`` defaults to ``False`` so that the Phase 1 / Phase 2
    separation cannot be broken by omission: a development call never scores
    the test split unless the caller explicitly asks for it, and the only
    caller that does is the deliberate historical re-evaluation path.
    """
    max_epochs = int(_ANN["max_epochs"] if max_epochs is None else max_epochs)
    batch_size = int(_ANN["batch_size"] if batch_size is None else batch_size)

    set_global_seeds(seed)
    X_train, y_train, class_weight, strategy_meta = _strategy_arrays(prepared, strategy, seed)

    model = build_and_compile(prepared.input_dim, architecture, learning_rate)
    n_parameters = int(model.count_params())

    started = time.perf_counter()
    history = model.fit(
        X_train,
        y_train,
        validation_data=(prepared.X_val, prepared.y_val),
        epochs=max_epochs,
        batch_size=batch_size,
        callbacks=[_early_stopping()],
        class_weight=class_weight,
        verbose=verbose,
        shuffle=True,
    )
    training_seconds = time.perf_counter() - started

    hist = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    val_losses = np.asarray(hist["val_loss"])
    best_epoch = int(np.argmin(val_losses)) + 1

    # Training metrics are computed on the arrays actually used to fit the
    # model (resampled arrays when random oversampling is active).
    prob_train = model.predict(X_train, verbose=0).ravel()
    prob_val = model.predict(prepared.X_val, verbose=0).ravel()

    record: Dict[str, object] = {
        "architecture": architecture,
        "hidden_units": list(_ANN["architectures"][architecture]),
        "learning_rate": float(learning_rate),
        "strategy": strategy,
        "n_parameters": n_parameters,
        "epochs_run": int(len(hist["loss"])),
        "max_epochs": max_epochs,
        "batch_size": batch_size,
        "best_epoch": best_epoch,
        "best_val_loss": float(val_losses.min()),
        "early_stopped": bool(len(hist["loss"]) < max_epochs),
        "train_accuracy_final": float(hist["accuracy"][-1]),
        "val_accuracy_final": float(hist["val_accuracy"][-1]),
        "train_loss_final": float(hist["loss"][-1]),
        "val_loss_final": float(hist["val_loss"][-1]),
        "val_accuracy_best": float(np.max(hist["val_accuracy"])),
        "training_time_seconds": float(training_seconds),
        "train_metrics_after_training": binary_metrics(y_train, prob_train),
        "val_metrics": binary_metrics(prepared.y_val, prob_val),
        "strategy_details": strategy_meta,
    }

    # Probabilities are kept in memory (underscore keys are not flattened into
    # the CSV) so that threshold selection can reuse them without retraining.
    record["_prob_train"] = prob_train
    record["_prob_val"] = prob_val

    if calculate_test:
        prob_test = model.predict(prepared.X_test, verbose=0).ravel()
        record["_prob_test"] = prob_test
        test_metrics = binary_metrics(prepared.y_test, prob_test)
        record["test_metrics"] = test_metrics
        record["test_accuracy"] = test_metrics["accuracy"]
        record["test_precision"] = test_metrics["precision"]
        record["test_recall"] = test_metrics["recall"]
        record["test_f1"] = test_metrics["f1"]
        record["test_roc_auc"] = test_metrics["roc_auc"]

    record["_model"] = model
    record["_history"] = hist
    return record


def flatten_record(record: Dict[str, object]) -> Dict[str, object]:
    """Drop non-serialisable objects and flatten the nested metric dicts."""
    flat: Dict[str, object] = {}
    for key, value in record.items():
        if key.startswith("_"):
            continue
        if key == "val_metrics":
            flat["val_accuracy"] = value["accuracy"]
            flat["val_precision"] = value["precision"]
            flat["val_recall"] = value["recall"]
            flat["val_f1"] = value["f1"]
            flat["val_roc_auc"] = value["roc_auc"]
            continue
        if key == "train_metrics_after_training":
            flat["train_accuracy"] = value["accuracy"]
            flat["train_precision"] = value["precision"]
            flat["train_recall"] = value["recall"]
            flat["train_f1"] = value["f1"]
            continue
        if key == "strategy_details":
            continue
        if key == "test_metrics":
            # The scalar test_* fields below carry the same information in a
            # column-friendly form; the nested dict is not written to CSV.
            continue
        flat[key] = value
    return flat
