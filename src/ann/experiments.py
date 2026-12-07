"""Experiment orchestration for the ANN part.

Two experiment blocks:

1. ``run_imbalance_study``  - compares "none", "class_weight" and
   "random_oversampling" (training set only) on the MEDIUM network and selects
   a strategy **from validation metrics**.
2. ``run_learning_rate_grid`` - the mandatory 3 architectures x 3 learning
   rates = 9 experiments using the selected strategy.

Model selection always uses **validation** metrics; test metrics are reported
for every configuration because section 4.6 of the specification requires them,
but they never influence the choice.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import pandas as pd

from src.ann.train import flatten_record, run_experiment
from src.config import CFG, DIRS, SEED, save_json
from src.evaluation.plots import plot_class_distribution_before_after, plot_params_vs_accuracy
from src.preprocessing.ann_preprocessing import PreparedData

_ANN = CFG["ann"]


# ---------------------------------------------------------------------------
# 1. Imbalance study
# ---------------------------------------------------------------------------
def run_imbalance_study(prepared: PreparedData, seed: int = SEED) -> Dict[str, object]:
    """Compare class-imbalance strategies on the validation set.

    All three runs use the MEDIUM architecture with lr = 0.001 so that the
    only varying factor is the strategy itself.
    """
    rows: List[Dict[str, object]] = []
    records: Dict[str, Dict[str, object]] = {}

    for strategy in _ANN["imbalance"]["strategies"]:
        record = run_experiment(
            prepared,
            architecture="MEDIUM",
            learning_rate=0.001,
            strategy=strategy,
            seed=seed,
            calculate_test=False,
        )
        records[strategy] = record
        val = record["val_metrics"]
        rows.append(
            {
                "strategy": strategy,
                "n_parameters": record["n_parameters"],
                "epochs_run": record["epochs_run"],
                "val_accuracy": val["accuracy"],
                "val_precision": val["precision"],
                "val_recall": val["recall"],
                "val_f1": val["f1"],
                "val_roc_auc": val["roc_auc"],
                "training_time_seconds": round(float(record["training_time_seconds"]), 2),
                "train_class_0": record["strategy_details"]["train_distribution_after"]["counts"]["0"],
                "train_class_1": record["strategy_details"]["train_distribution_after"]["counts"]["1"],
            }
        )

    table = pd.DataFrame(rows)

    # Selection rule (validation only): highest F1 for the failure class, then
    # highest recall (failure detection matters most), then highest accuracy.
    ranked = table.sort_values(
        by=["val_f1", "val_recall", "val_accuracy"], ascending=False
    ).reset_index(drop=True)
    selected = str(ranked.loc[0, "strategy"])

    out_dir = DIRS["results_ann"]
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "imbalance_strategy_comparison.csv", index=False)

    # Before / after distribution plots for the resampling strategy.
    resampling = records.get("random_oversampling")
    if resampling is not None:
        details = resampling["strategy_details"]
        plot_class_distribution_before_after(
            details["train_distribution_before"]["counts"],
            details["train_distribution_after"]["counts"],
            "Random oversampling - training split only",
            "07_oversampling_before_after.png",
        )

    baseline_counts = {
        "0": prepared.splits.train["Machine failure"].value_counts().get(0, 0),
        "1": prepared.splits.train["Machine failure"].value_counts().get(1, 0),
    }

    payload = {
        "comparison": table.to_dict(orient="records"),
        "selected_strategy": selected,
        "selection_rule": (
            "Highest validation F1 for the failure class, then recall, then accuracy. "
            "Test metrics were not computed for this study."
        ),
        "training_class_distribution_before": baseline_counts,
        "note": (
            "Resampling is applied to the training split only; validation and test "
            "splits are never resampled."
        ),
    }
    save_json(payload, out_dir / "imbalance_strategy.json")
    return payload


# ---------------------------------------------------------------------------
# 2. Learning-rate x architecture grid (9 experiments)
# ---------------------------------------------------------------------------
def run_learning_rate_grid(
    prepared: PreparedData, strategy: str, seed: int = SEED
) -> pd.DataFrame:
    """Execute the 9 mandatory experiments and persist the comparison table."""
    rows: List[Dict[str, object]] = []
    histories: Dict[str, Dict[str, List[float]]] = {}

    for architecture in _ANN["architectures"]:
        for learning_rate in _ANN["learning_rates"]:
            record = run_experiment(
                prepared,
                architecture=architecture,
                learning_rate=float(learning_rate),
                strategy=strategy,
                seed=seed,
                calculate_test=True,
            )
            rows.append(flatten_record(record))
            histories[f"{architecture}_lr{learning_rate}"] = record["_history"]

    table = pd.DataFrame(rows)

    out_dir = DIRS["results_ann"]
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "ann_experiments.csv", index=False)

    # Validation-based ranking with a deterministic tie-break.
    order = table.sort_values(
        by=["val_accuracy", "best_val_loss", "n_parameters"],
        ascending=[False, True, True],
    ).index
    ranks = {position: rank for rank, position in enumerate(order, start=1)}
    table["rank_by_validation"] = table.index.map(ranks).astype(int)
    table.to_csv(out_dir / "ann_experiments.csv", index=False)

    plot_params_vs_accuracy(table)

    save_json(
        {
            "strategy": strategy,
            "n_experiments": int(len(table)),
            "histories": histories,
            "columns": list(table.columns),
        },
        out_dir / "ann_histories.json",
    )
    return table


def select_best(table: pd.DataFrame) -> Dict[str, object]:
    """Pick the best configuration using validation metrics only.

    Ranking keys, in order: validation accuracy (desc), best validation loss
    (asc), number of parameters (asc, simplest model wins a tie).
    """
    ordered = table.sort_values(
        by=["val_accuracy", "best_val_loss", "n_parameters"],
        ascending=[False, True, True],
    ).reset_index(drop=True)
    best = ordered.iloc[0]
    return {
        "architecture": str(best["architecture"]),
        "learning_rate": float(best["learning_rate"]),
        "strategy": str(best["strategy"]),
        "n_parameters": int(best["n_parameters"]),
        "val_accuracy": float(best["val_accuracy"]),
        "best_val_loss": float(best["best_val_loss"]),
        "epochs_run": int(best["epochs_run"]),
        "selection_basis": "validation accuracy, then validation loss, then parameter count",
    }


def format_comparison_table(table: pd.DataFrame) -> pd.DataFrame:
    """Select and rename the report columns required by section 4.6."""
    columns = {
        "architecture": "Architecture",
        "learning_rate": "Learning rate",
        "n_parameters": "Parameters",
        "train_accuracy": "Train acc.",
        "val_accuracy": "Val acc.",
        "best_val_loss": "Val loss",
        "test_accuracy": "Test acc.",
        "test_precision": "Test precision",
        "test_recall": "Test recall",
        "test_f1": "Test F1",
        "test_roc_auc": "Test ROC-AUC",
        "training_time_seconds": "Train time (s)",
    }
    available = [c for c in columns if c in table.columns]
    report = table[available].rename(columns=columns).copy()
    report["Train time (s)"] = report["Train time (s)"].round(2)
    for column in report.columns:
        if report[column].dtype.kind == "f":
            report[column] = report[column].round(4)
    return report
