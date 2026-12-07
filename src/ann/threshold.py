"""Validation-based decision-threshold optimisation for the ANN classifier.

Why this module exists
----------------------
The network is trained with binary cross-entropy on a 3.39 % positive class.
Its output is a probability, but a *decision* requires a threshold, and 0.5 is
an arbitrary default that is known to under-predict the minority class.

The threshold is therefore selected **only from validation predictions**:

1. every candidate threshold in ``ann.threshold`` (0.05 .. 0.95, step 0.01,
   plus exactly 0.50) is applied to the validation probabilities;
2. the objective (validation F1 of the failure class) is computed for each;
3. ties are broken by validation recall, then accuracy, then proximity to 0.5.

The test set is never touched here: this module only receives arrays produced
on the validation split. The selected threshold is stored in
``results/ann/threshold_optimization.json`` and in the model metadata, and is
reused for the single final test evaluation.
"""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

from src.config import CFG

_ANN = CFG["ann"]
_THRESHOLD_CFG = _ANN.get("threshold", {})


def candidate_thresholds() -> np.ndarray:
    """Evenly spaced threshold grid from the configuration (0.5 included)."""
    low = float(_THRESHOLD_CFG.get("search_min", 0.05))
    high = float(_THRESHOLD_CFG.get("search_max", 0.95))
    step = float(_THRESHOLD_CFG.get("search_step", 0.01))
    grid = np.arange(low, high + step / 2.0, step)
    grid = np.round(grid, 4)
    if 0.5 not in grid:
        grid = np.sort(np.append(grid, 0.5))
    return grid


def optimize_threshold(
    y_true: Sequence[float],
    y_prob: Sequence[float],
    objective: str = "f1",
) -> Dict[str, object]:
    """Select the decision threshold on validation predictions only."""
    from src.evaluation.metrics import binary_metrics

    y_true = np.asarray(y_true).astype(int).ravel()
    y_prob = np.asarray(y_prob, dtype=np.float64).ravel()
    if len(y_true) != len(y_prob):
        raise ValueError("y_true and y_prob must have the same length.")

    rows: List[Dict[str, object]] = []
    for threshold in candidate_thresholds():
        metrics = binary_metrics(y_true, y_prob, threshold=float(threshold))
        rows.append(
            {
                "threshold": float(threshold),
                "accuracy": metrics["accuracy"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "n_predicted_positive": metrics["n_predicted_positive"],
            }
        )

    def sort_key(row: Dict[str, object]) -> tuple:
        # Maximise the objective, then recall, then accuracy, then keep the
        # operating point as close as possible to the conventional 0.5.
        return (
            -float(row[objective]),
            -float(row["recall"]),
            -float(row["accuracy"]),
            abs(float(row["threshold"]) - 0.5),
        )

    ranked = sorted(rows, key=sort_key)
    best = ranked[0]
    selected = float(best["threshold"])

    return {
        "selected_threshold": selected,
        "objective": objective,
        "rule": (
            f"Maximise validation {objective} of the failure class; ties are "
            "broken by validation recall, then accuracy, then proximity to 0.5. "
            "Computed on validation predictions only."
        ),
        "validation_metrics_at_selected_threshold": binary_metrics(
            y_true, y_prob, threshold=selected
        ),
        "validation_metrics_at_0_5": binary_metrics(y_true, y_prob, threshold=0.5),
        "search_space": {
            "min": float(candidate_thresholds().min()),
            "max": float(candidate_thresholds().max()),
            "step": float(_THRESHOLD_CFG.get("search_step", 0.01)),
            "n_candidates": int(len(rows)),
            "n_validation_samples": int(len(y_true)),
            "n_validation_failures": int(y_true.sum()),
        },
        "candidates": rows,
    }
