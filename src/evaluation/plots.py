"""Figure generation for EDA, ANN evaluation and RNN forecasting.

Every function writes a PNG and returns its path so notebooks can display the
saved file without recomputing anything.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from src.config import DIRS, setup_matplotlib

setup_matplotlib()
import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay  # noqa: E402

ANN_FIG = DIRS["figures_ann"]
RNN_FIG = DIRS["figures_rnn"]
GLOBAL_FIG = DIRS["figures_global"]

PALETTE = {"0": "#2E86AB", "1": "#D1495B", "accent": "#EDAE49"}


def _save(fig, directory: Path, name: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / name
    fig.savefig(target)
    plt.close(fig)
    return target


# ---------------------------------------------------------------------------
# Part 1 - ANN exploratory analysis
# ---------------------------------------------------------------------------
def plot_numeric_distributions(
    frame: pd.DataFrame, columns: Sequence[str], name: str = "01_numeric_distributions.png"
) -> Path:
    n = len(columns)
    fig, axes = plt.subplots(2, (n + 1) // 2, figsize=(4.2 * ((n + 1) // 2), 6.4))
    axes = np.atleast_1d(axes).ravel()
    for ax, column in zip(axes, columns):
        sns.histplot(frame[column], bins=40, kde=True, ax=ax, color=PALETTE["0"])
        ax.set_title(column, fontsize=10)
        ax.set_xlabel("")
        ax.set_ylabel("Count")
    for ax in axes[len(columns) :]:
        ax.axis("off")
    fig.suptitle("Numerical feature distributions (AI4I 2020)", fontsize=12)
    return _save(fig, ANN_FIG, name)


def plot_categorical(frame: pd.DataFrame, column: str = "Type") -> Path:
    fig, ax = plt.subplots(figsize=(6, 3.8))
    order = frame[column].value_counts().index
    sns.countplot(data=frame, x=column, order=order, ax=ax, palette="crest", hue=column, legend=False)
    for container in ax.containers:
        ax.bar_label(container, fontsize=9)
    ax.set_title(f"Product type distribution ({column})")
    ax.set_xlabel("Quality variant")
    ax.set_ylabel("Count")
    return _save(fig, ANN_FIG, "02_type_distribution.png")


def plot_target_balance(frame: pd.DataFrame, target: str = "Machine failure") -> Path:
    counts = frame[target].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(5.6, 4))
    bars = ax.bar(
        ["No failure (0)", "Failure (1)"],
        [counts.get(0, 0), counts.get(1, 0)],
        color=[PALETTE["0"], PALETTE["1"]],
    )
    total = counts.sum()
    for bar, value in zip(bars, [counts.get(0, 0), counts.get(1, 0)]):
        ax.annotate(
            f"{value} ({value / total:.2%})",
            (bar.get_x() + bar.get_width() / 2, value),
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_ylabel("Count")
    ax.set_title("Target class distribution - strong imbalance")
    return _save(fig, ANN_FIG, "03_target_distribution.png")


def plot_correlation_matrix(
    frame: pd.DataFrame, numerical: Sequence[str], target: str = "Machine failure"
) -> Path:
    columns = list(numerical) + [target]
    corr = frame[columns].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(7.2, 5.8))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        square=True,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Correlation matrix - numerical features vs target")
    return _save(fig, ANN_FIG, "04_correlation_matrix.png")


def plot_outliers(frame: pd.DataFrame, numerical: Sequence[str]) -> Path:
    n = len(numerical)
    fig, axes = plt.subplots(1, n, figsize=(3.6 * n, 4.2))
    axes = np.atleast_1d(axes).ravel()
    for ax, column in zip(axes, numerical):
        sns.boxplot(y=frame[column], ax=ax, color="#9BC1BC", width=0.5)
        ax.set_title(column, fontsize=9)
        ax.set_ylabel("")
    fig.suptitle("Outlier inspection (box plots, raw scale)", fontsize=12)
    return _save(fig, ANN_FIG, "05_outliers_boxplots.png")


def plot_missing_heatmap(frame: pd.DataFrame) -> Optional[Path]:
    if not frame.isna().any().any():
        return None
    fig, ax = plt.subplots(figsize=(8, 3))
    sns.heatmap(frame.isna(), cbar=False, ax=ax)
    ax.set_title("Missing-value map")
    return _save(fig, ANN_FIG, "06_missing_values.png")


def plot_class_distribution_before_after(
    before: Dict[str, int], after: Dict[str, int], title: str, name: str
) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, counts, label in zip(
        axes, (before, after), ("Before resampling (training set)", "After resampling (training set)")
    ):
        bars = ax.bar(
            ["No failure", "Failure"],
            [counts.get("0", counts.get(0, 0)), counts.get("1", counts.get(1, 0))],
            color=[PALETTE["0"], PALETTE["1"]],
        )
        for bar in bars:
            ax.annotate(
                f"{int(bar.get_height())}",
                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                ha="center",
                va="bottom",
                fontsize=9,
            )
        ax.set_title(label, fontsize=10)
        ax.set_ylabel("Count")
    fig.suptitle(title, fontsize=12)
    return _save(fig, ANN_FIG, name)


# ---------------------------------------------------------------------------
# Part 1 - ANN training / evaluation
# ---------------------------------------------------------------------------
def plot_training_curves(history: Dict[str, List[float]], title: str, name: str) -> Path:
    epochs = range(1, len(history["loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, metric, label in zip(axes, ("accuracy", "loss"), ("Accuracy", "Loss")):
        ax.plot(epochs, history[metric], label="Train", color=PALETTE["0"], linewidth=1.6)
        key = f"val_{metric}"
        if key in history:
            ax.plot(epochs, history[key], label="Validation", color=PALETTE["1"], linewidth=1.6)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(label)
        ax.set_title(f"{label} per epoch")
        ax.legend()
    fig.suptitle(title, fontsize=12)
    return _save(fig, ANN_FIG, name)


def plot_params_vs_accuracy(
    results: "pd.DataFrame",
    name: str = "09_params_vs_val_accuracy.png",
    title: str = "Validation accuracy vs number of parameters (9 experiments)",
) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4.6))
    markers = {0.01: "o", 0.001: "s", 0.0001: "^"}
    for lr, group in results.groupby("learning_rate"):
        ax.scatter(
            group["n_parameters"],
            group["val_accuracy"],
            s=90,
            marker=markers.get(float(lr), "o"),
            label=f"lr = {lr}",
        )
    # Annotate architecture names.
    for _, row in results.iterrows():
        ax.annotate(
            row["architecture"],
            (row["n_parameters"], row["val_accuracy"]),
            textcoords="offset points",
            xytext=(6, -10),
            fontsize=7,
            alpha=0.75,
        )
    ax.set_xlabel("Trainable parameters")
    ax.set_ylabel("Validation accuracy")
    ax.set_title(title)
    ax.legend(title="Learning rate")
    return _save(fig, ANN_FIG, name)


def plot_confusion(y_true, y_prob, threshold: float = 0.5, name: str = "10_confusion_matrix.png") -> Path:
    y_true = np.asarray(y_true).astype(int).ravel()
    y_pred = (np.asarray(y_prob).ravel() >= threshold).astype(int)
    fig, ax = plt.subplots(figsize=(4.8, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
        labels=[0, 1],
        display_labels=["No failure", "Failure"],
        cmap="Blues",
        ax=ax,
        colorbar=False,
    )
    ax.set_title("Confusion matrix - test set")
    return _save(fig, ANN_FIG, name)


def plot_roc(y_true, y_prob, auc: Optional[float], name: str = "11_roc_curve.png") -> Optional[Path]:
    y_true = np.asarray(y_true).astype(int).ravel()
    if len(np.unique(y_true)) < 2:
        return None
    from sklearn.metrics import auc as area_under_curve, roc_curve

    fpr, tpr, _thresholds = roc_curve(y_true, np.asarray(y_prob, dtype=np.float64).ravel())
    computed_auc = float(area_under_curve(fpr, tpr))
    fig, ax = plt.subplots(figsize=(5, 4.2))
    ax.plot(fpr, tpr, color=PALETTE["1"], linewidth=1.8,
            label=f"ROC (AUC = {computed_auc:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=1, label="Chance")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.legend(loc="lower right")
    ax.set_title(f"ROC curve - test set (AUC = {auc:.4f})" if auc else "ROC curve - test set")
    return _save(fig, ANN_FIG, name)


def plot_probability_distribution(
    y_true, y_prob, threshold: float = 0.5, name: str = "12_probability_distribution.png"
) -> Path:
    y_true = np.asarray(y_true).astype(int).ravel()
    y_prob = np.asarray(y_prob).ravel()
    fig, ax = plt.subplots(figsize=(7.4, 4))
    for label, color, text in ((0, PALETTE["0"], "No failure"), (1, PALETTE["1"], "Failure")):
        mask = y_true == label
        if mask.any():
            ax.hist(y_prob[mask], bins=40, alpha=0.65, color=color, label=f"{text} (n={mask.sum()})")
    ax.axvline(
        threshold,
        color="black",
        linestyle="--",
        linewidth=1,
        label=f"threshold = {threshold:.2f}",
    )
    ax.set_xlabel("Predicted failure probability")
    ax.set_ylabel("Count")
    ax.set_title("Predicted probability distribution by true class (test set)")
    ax.legend()
    return _save(fig, ANN_FIG, name)


# ---------------------------------------------------------------------------
# Part 2 - RNN
# ---------------------------------------------------------------------------
def plot_temperature_series(
    serie: np.ndarray, splits: Dict[str, tuple], name: str = "01_temperature_series.png"
) -> Path:
    fig, ax = plt.subplots(figsize=(12, 4.2))
    for label, (start, end), color in (
        ("Train (70%)", splits["train"], "#2E86AB"),
        ("Validation (15%)", splits["validation"], "#EDAE49"),
        ("Test (15%)", splits["test"], "#D1495B"),
    ):
        ax.plot(np.arange(start, end), serie[start:end], color=color, linewidth=0.8, label=label)
    for index in (splits["validation"][0], splits["test"][0]):
        ax.axvline(index, color="black", linestyle=":", linewidth=1)
    ax.set_xlabel("Measurement index (1 point = 10 min)")
    ax.set_ylabel("Temperature (°C)")
    ax.set_title("Simulated IoT temperature series - chronological 70/15/15 split")
    ax.legend(loc="upper right", fontsize=8)
    return _save(fig, RNN_FIG, name)


def plot_first_days(serie: np.ndarray, days: int = 7, name: str = "02_first_week_zoom.png") -> Path:
    n = 144 * days
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.plot(np.arange(n), serie[:n], color=PALETTE["0"], linewidth=1)
    for day in range(days + 1):
        ax.axvline(day * 144, color="grey", linestyle=":", linewidth=0.8)
    ax.set_xlabel("Measurement index (144 per day)")
    ax.set_ylabel("Temperature (°C)")
    ax.set_title(f"First {days} days - daily and weekly cycles are visible")
    return _save(fig, RNN_FIG, name)


def plot_actual_vs_predicted(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str,
    name: str,
    zoom: int = 600,
    ylabel: str = "Temperature (°C)",
) -> Path:
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    fig, ax = plt.subplots(figsize=(12, 4.2))
    limit = min(zoom, len(y_true))
    ax.plot(np.arange(limit), y_true[:limit], color="#1d3557", linewidth=1.3, label="Actual")
    ax.plot(np.arange(limit), y_pred[:limit], color=PALETTE["1"], linewidth=1.1, label="Predicted")
    ax.set_xlabel("Test sample index")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    return _save(fig, RNN_FIG, name)


def plot_scatter_identity(
    y_true: np.ndarray, y_pred: np.ndarray, title: str, name: str
) -> Path:
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    fig, ax = plt.subplots(figsize=(5, 4.6))
    ax.scatter(y_true, y_pred, s=8, alpha=0.35, color=PALETTE["0"])
    low, high = float(min(y_true.min(), y_pred.min())), float(max(y_true.max(), y_pred.max()))
    ax.plot([low, high], [low, high], linestyle="--", color=PALETTE["1"], linewidth=1)
    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted")
    ax.set_title(title)
    return _save(fig, RNN_FIG, name)


def plot_rnn_training_curves(
    history: Dict[str, List[float]], title: str, name: str
) -> Path:
    epochs = range(1, len(history["loss"]) + 1)
    fig, ax = plt.subplots(figsize=(6.6, 4))
    ax.plot(epochs, history["loss"], label="Train MSE", color=PALETTE["0"])
    ax.plot(epochs, history["val_loss"], label="Validation MSE", color=PALETTE["1"])
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE (normalised)")
    ax.set_title(title)
    ax.legend()
    return _save(fig, RNN_FIG, name)


def plot_window_experiments(
    results: pd.DataFrame, name: str = "05_window_experiments.png"
) -> Path:
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    width = 0.35
    windows = list(results["window"].unique())
    positions = np.arange(len(windows))
    for offset, (model, group) in zip((-width / 2, width / 2), results.groupby("model")):
        values = [float(group.loc[group["window"] == w, "test_mae"].iloc[0]) for w in windows]
        bars = ax.bar(positions + offset, values, width, label=model)
        for bar, value in zip(bars, values):
            ax.annotate(f"{value:.4f}", (bar.get_x() + bar.get_width() / 2, value),
                        ha="center", va="bottom", fontsize=8)
    ax.set_xticks(positions)
    ax.set_xticklabels([f"{w} ({w * 10 // 60} h)" for w in windows])
    ax.set_xlabel("Window size (measurements, history duration)")
    ax.set_ylabel("Test MAE (normalised)")
    ax.set_title("Window-size sensitivity: MLP vs LSTM")
    ax.legend()
    return _save(fig, RNN_FIG, name)


def plot_model_comparison(
    results: pd.DataFrame, name: str = "06_model_comparison.png"
) -> Path:
    fig, ax = plt.subplots(figsize=(7.2, 4))
    labels = results["model"].tolist()
    values = results["test_mae"].tolist()
    bars = ax.bar(labels, values, color=["#8d99ae", "#2E86AB", "#6A4C93", "#D1495B"])
    for bar, value in zip(bars, values):
        ax.annotate(f"{value:.4f}", (bar.get_x() + bar.get_width() / 2, value),
                    ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Test MAE (normalised)")
    ax.set_title("Naive baseline vs neural models (window = 48)")
    return _save(fig, RNN_FIG, name)


def plot_error_distribution(
    errors: Dict[str, np.ndarray], name: str = "07_error_distributions.png"
) -> Path:
    fig, ax = plt.subplots(figsize=(7.6, 4))
    for (label, values), color in zip(errors.items(), ("#8d99ae", "#2E86AB", "#6A4C93", "#D1495B")):
        ax.hist(np.abs(np.asarray(values).ravel()), bins=60, histtype="step", linewidth=1.4,
                label=label, color=color)
    ax.set_xlabel("Absolute error (normalised)")
    ax.set_ylabel("Count")
    ax.set_yscale("log")
    ax.set_title("Absolute-error distribution on the test set")
    ax.legend()
    return _save(fig, RNN_FIG, name)


def plot_scaled_comparison(
    results: pd.DataFrame, name: str = "08_comparison_table.png"
) -> Path:
    """Render the model comparison table as an image for reports."""
    fig, ax = plt.subplots(figsize=(6.8, 0.6 + 0.5 * len(results)))
    ax.axis("off")
    table = ax.table(
        cellText=results.astype(str).values,
        colLabels=results.columns,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.6)
    for (row, _col), cell in table.get_celld().items():
        if row == 0:
            cell.set_facecolor("#dce6f1")
            cell.set_text_props(weight="bold")
    ax.set_title("MLP / SimpleRNN / LSTM comparison", pad=14)
    return _save(fig, RNN_FIG, name)


def plot_ann_experiment_heatmap(
    results: pd.DataFrame, name: str = "13_experiment_heatmap.png"
) -> Path:
    pivot = results.pivot(index="architecture", columns="learning_rate", values="val_accuracy")
    ordered = [a for a in ("SMALL", "MEDIUM", "LARGE") if a in pivot.index]
    pivot = pivot.loc[ordered]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    sns.heatmap(pivot, annot=True, fmt=".4f", cmap="YlGnBu", ax=ax)
    ax.set_title("Validation accuracy by architecture and learning rate")
    ax.set_xlabel("Learning rate")
    ax.set_ylabel("Architecture")
    return _save(fig, ANN_FIG, name)
