"""Preprocessing for the RNN temperature-forecasting task.

Everything follows the subject exactly:

* chronological 70 % / 15 % / 15 % split (no shuffling);
* normalisation with the training mean and standard deviation only;
* sliding windows of ``FENETRE`` past measurements to predict the next one;
* windows are built **inside** each split so no window crosses a split
  boundary (documented explicitly in ``docs/TECHNICAL_DOCUMENTATION.md``).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

from src.config import CFG

_RNN = CFG["rnn"]
FENETRE = int(_RNN["default_window"])


@dataclass
class Normalization:
    """Training-only standardisation parameters."""

    mean: float
    std: float

    def transform(self, series: np.ndarray) -> np.ndarray:
        return (np.asarray(series, dtype=np.float64) - self.mean) / self.std

    def inverse(self, values: np.ndarray) -> np.ndarray:
        return np.asarray(values, dtype=np.float64) * self.std + self.mean


def chronological_split(serie: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split the series in time order: 70 % train, 15 % val, 15 % test.

    Identical to the subject's ``int(0.70 * N)`` / ``int(0.15 * N)`` slicing.
    """
    N = len(serie)
    n_train = int(_RNN["train_ratio"] * N)
    n_val = int(_RNN["val_ratio"] * N)
    train_s = serie[:n_train]
    val_s = serie[n_train : n_train + n_val]
    test_s = serie[n_train + n_val :]
    return train_s, val_s, test_s


def fit_normalization(train_s: np.ndarray) -> Normalization:
    """Estimate ``mu`` and ``sigma`` from the TRAINING split only."""
    return Normalization(mean=float(np.mean(train_s)), std=float(np.std(train_s)))


def fenetrer(s: np.ndarray, fenetre: int = FENETRE):
    """Complete the professor's sliding-window function.

    ``X[i] = s[i : i + fenetre]`` and ``y[i] = s[i + fenetre]``.

    Returns
    -------
    X : ndarray, shape (len(s) - fenetre, fenetre, 1)
    y : ndarray, shape (len(s) - fenetre,)
    """
    if fenetre < 1:
        raise ValueError("Window size must be >= 1.")
    if len(s) <= fenetre:
        raise ValueError(
            f"Series of length {len(s)} is too short for a window of {fenetre}."
        )

    X, y = [], []
    for i in range(len(s) - fenetre):
        X.append(s[i : i + fenetre])
        y.append(s[i + fenetre])

    return (
        np.array(X, dtype="float32")[..., np.newaxis],
        np.array(y, dtype="float32"),
    )


@dataclass
class RNNData:
    """All arrays required by the RNN experiments."""

    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    normalization: Normalization
    window: int
    raw_train: np.ndarray
    raw_val: np.ndarray
    raw_test: np.ndarray

    @property
    def input_shape(self) -> Tuple[int, int]:
        return (self.window, 1)


def build_rnn_data(
    serie: np.ndarray, window: int = FENETRE
) -> RNNData:
    """Chronological split -> training-only normalisation -> windowing."""
    raw_train, raw_val, raw_test = chronological_split(serie)
    norm = fit_normalization(raw_train)

    train_s = norm.transform(raw_train)
    val_s = norm.transform(raw_val)
    test_s = norm.transform(raw_test)

    X_train, y_train = fenetrer(train_s, window)
    X_val, y_val = fenetrer(val_s, window)
    X_test, y_test = fenetrer(test_s, window)

    return RNNData(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        normalization=norm,
        window=window,
        raw_train=raw_train,
        raw_val=raw_val,
        raw_test=raw_test,
    )


def test_split_bounds(serie: np.ndarray) -> Tuple[int, int]:
    """Absolute ``[start, end)`` index range of the chronological test split."""
    n = len(serie)
    n_train = int(_RNN["train_ratio"] * n)
    n_val = int(_RNN["val_ratio"] * n)
    return n_train + n_val, n


def common_target_indices(serie: np.ndarray, windows) -> Tuple[int, int]:
    """Target indices that every requested window size can predict.

    A window of size ``w`` predicting target ``t`` uses observations
    ``serie[t-w : t]``. Requiring the whole window to stay inside the test
    split gives ``t >= test_start + w``; intersecting over the window sizes
    therefore starts at ``test_start + max(windows)``. The result is a single
    common set of target timestamps, so MAE values become directly
    comparable across window sizes.
    """
    test_start, n = test_split_bounds(serie)
    start = test_start + int(max(windows))
    if start >= n:
        raise ValueError(
            f"No common target index remains (test_start={test_start}, "
            f"max_window={max(windows)}, N={n})."
        )
    return start, n


def common_test_windows(
    serie: np.ndarray,
    window: int,
    target_start: int,
    normalization: Normalization,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build test windows that all end on the same target timestamps.

    Every input contains only measurements strictly before its target, all
    inside the test split; no future observation is used and no window crosses
    the validation/test boundary.
    """
    if target_start - int(window) < 0:
        raise ValueError("target_start is smaller than the window size.")
    z = normalization.transform(serie)
    X = np.stack(
        [z[t - int(window) : t] for t in range(int(target_start), len(z))]
    )[..., np.newaxis]
    y = z[int(target_start) :]
    return X.astype("float32"), y.astype("float32")


def build_common_target_data(
    serie: np.ndarray, window: int, target_start: int
) -> RNNData:
    """Same training/validation data, test windows restricted to common targets."""
    from dataclasses import replace

    data = build_rnn_data(serie, window=int(window))
    X_test, y_test = common_test_windows(
        serie, int(window), int(target_start), data.normalization
    )
    return replace(data, X_test=X_test, y_test=y_test)


def naive_forecast_mae(X_test: np.ndarray, y_test: np.ndarray) -> float:
    """Naive baseline: next value == last observed value (in normalised space)."""
    return float(np.mean(np.abs(X_test[:, -1, 0] - y_test)))


def describe_windowing(data: RNNData) -> Dict[str, object]:
    """Metadata about the windowing scheme and its boundaries."""
    return {
        "window": data.window,
        "history_duration": {
            "measurements": data.window,
            "minutes": data.window * int(_RNN["sampling_minutes"]),
            "hours": round(data.window * int(_RNN["sampling_minutes"]) / 60, 2),
        },
        "horizon": {
            "measurements": 1,
            "minutes": int(_RNN["sampling_minutes"]),
        },
        "split_lengths": {
            "train": int(len(data.raw_train)),
            "validation": int(len(data.raw_val)),
            "test": int(len(data.raw_test)),
        },
        "window_counts": {
            "train": int(len(data.X_train)),
            "validation": int(len(data.X_val)),
            "test": int(len(data.X_test)),
        },
        "shapes": {
            "X_train": list(data.X_train.shape),
            "y_train": list(data.y_train.shape),
            "X_val": list(data.X_val.shape),
            "y_val": list(data.y_val.shape),
            "X_test": list(data.X_test.shape),
            "y_test": list(data.y_test.shape),
        },
        "normalization": {
            "mean": data.normalization.mean,
            "std": data.normalization.std,
            "fitted_on": "training split only",
        },
        "boundary_policy": (
            "Windows are generated independently inside each chronological "
            "split, so no window contains observations from a later split and "
            "no target crosses a split boundary. Each split therefore yields "
            "len(split) - window samples."
        ),
    }
