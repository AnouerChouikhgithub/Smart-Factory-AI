"""Metric helpers shared by the ANN and RNN pipelines."""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)


def binary_metrics(
    y_true: Sequence[float],
    y_prob: Sequence[float],
    threshold: float = 0.5,
) -> Dict[str, object]:
    """Accuracy, precision, recall, F1 (failure class) and ROC-AUC."""
    y_true = np.asarray(y_true).astype(int).ravel()
    y_prob = np.asarray(y_prob, dtype=np.float64).ravel()
    y_pred = (y_prob >= threshold).astype(int)

    metrics: Dict[str, object] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "threshold": float(threshold),
        "n": int(len(y_true)),
        "n_predicted_positive": int(y_pred.sum()),
    }
    # ROC-AUC is undefined when a split contains a single class.
    if len(np.unique(y_true)) > 1:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))
    else:
        metrics["roc_auc"] = None

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    metrics["confusion_matrix"] = {
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }
    return metrics


def classification_report_dict(y_true, y_prob, threshold: float = 0.5) -> Dict[str, object]:
    y_true = np.asarray(y_true).astype(int).ravel()
    y_pred = (np.asarray(y_prob, dtype=np.float64).ravel() >= threshold).astype(int)
    return classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["No failure (0)", "Failure (1)"],
        output_dict=True,
        zero_division=0,
    )


def regression_metrics(y_true, y_pred) -> Dict[str, float]:
    """MAE (primary, as in the subject), MSE, RMSE and R²."""
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
    mse = float(mean_squared_error(y_true, y_pred))
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "r2": float(r2_score(y_true, y_pred)),
        "n": int(len(y_true)),
    }
