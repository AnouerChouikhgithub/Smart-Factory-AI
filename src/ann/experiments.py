"""Experiment orchestration for the ANN part.

Three blocks, each with an explicit purpose:

1. ``run_imbalance_study`` - compares "none", "class_weight" and
   "random_oversampling" (training split only) on the MEDIUM network and
   selects a strategy **from validation metrics** (validation F1).
2. ``run_learning_rate_grid`` - the mandatory 3 architectures x 3 learning
   rates = 9 experiments, evaluated on training + validation data only.
3. ``select_best`` - operational model selection from validation metrics.

Separation of phases
--------------------
Phase 1 (development) produces ``results/ann/ann_experiments.csv`` with
training and validation metrics only: no candidate ever sees the test set.
Phase 2 (final evaluation, ``src.ann.evaluate.final_evaluation``) trains the
selected configuration once, selects the threshold on validation predictions,
and only then evaluates the test split once.

The historical exploratory table that did contain test metrics for all nine
candidates is kept, clearly labelled, under
``results/ann/historical/`` and was not used for the new selection.
"""
from __future__ import annotations

from typing import Dict, List

import pandas as pd

from src.ann.train import flatten_record, run_experiment
from src.config import CFG, DIRS, SEED, save_json
from src.evaluation.plots import plot_class_distribution_before_after, plot_params_vs_accuracy
from src.preprocessing.ann_preprocessing import PreparedData

_ANN = CFG["ann"]
_SELECTION = _ANN.get("selection", {})
PRIMARY_METRIC = str(_SELECTION.get("primary_metric", "val_f1"))
TIE_BREAKERS = list(_SELECTION.get("tie_breakers", ["val_recall", "val_accuracy", "best_val_loss"]))


def _selection_order(table: pd.DataFrame) -> pd.DataFrame:
    """Sort a results table with the documented validation-only criterion."""
    columns = [PRIMARY_METRIC] + TIE_BREAKERS + ["n_parameters"]
    ascending = []
    for column in columns:
        if column == "best_val_loss" or column == "n_parameters":
            ascending.append(True)
        else:
            ascending.append(False)
    return table.sort_values(by=columns, ascending=ascending)


# ---------------------------------------------------------------------------
# 1. Imbalance study
# ---------------------------------------------------------------------------
def run_imbalance_study(prepared: PreparedData, seed: int = SEED) -> Dict[str, object]:
    """Compare class-imbalance strategies on the validation set.

    All three runs use the MEDIUM architecture with lr = 0.001 so that the
    only varying factor is the strategy itself. Selection uses validation F1
    (then recall, then accuracy) - the same primary criterion as the model
    grid, so the two decisions cannot contradict each other.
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
    validation_counts = {
        "0": prepared.splits.val["Machine failure"].value_counts().get(0, 0),
        "1": prepared.splits.val["Machine failure"].value_counts().get(1, 0),
    }
    test_counts = {
        "0": prepared.splits.test["Machine failure"].value_counts().get(0, 0),
        "1": prepared.splits.test["Machine failure"].value_counts().get(1, 0),
    }

    payload = {
        "comparison": table.to_dict(orient="records"),
        "selected_strategy": selected,
        "selection_rule": (
            "Highest validation F1 for the failure class, then recall, then accuracy. "
            "Test metrics were not computed for this study."
        ),
        "training_class_distribution_before": baseline_counts,
        "class_distributions": {
            "train_original": baseline_counts,
            "train_after_strategy": {
                str(strategy): record["strategy_details"]["train_distribution_after"]["counts"]
                for strategy, record in records.items()
            },
            "validation_untouched": validation_counts,
            "test_untouched": test_counts,
        },
        "note": (
            "Resampling is applied to the training split only; validation and test "
            "splits are never resampled. Class weights are computed from the "
            "training labels only."
        ),
    }
    save_json(payload, out_dir / "imbalance_strategy.json")
    return payload


# ---------------------------------------------------------------------------
# 2. Learning-rate x architecture grid (9 experiments, validation only)
# ---------------------------------------------------------------------------
def run_learning_rate_grid(
    prepared: PreparedData,
    strategy: str,
    seed: int = SEED,
    calculate_test: bool = False,
) -> pd.DataFrame:
    """Execute the 9 mandatory experiments and persist the comparison table.

    ``calculate_test`` defaults to ``False``: during development no candidate
    is scored on the test split. It exists only so that a deliberate,
    documented re-evaluation of historical behaviour remains possible.
    """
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
                calculate_test=calculate_test,
            )
            rows.append(flatten_record(record))
            histories[f"{architecture}_lr{learning_rate}"] = record["_history"]

    table = pd.DataFrame(rows)

    out_dir = DIRS["results_ann"]
    out_dir.mkdir(parents=True, exist_ok=True)

    # Validation-only ranking with the documented criterion.
    order = _selection_order(table).index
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
            "test_evaluated_during_development": bool(calculate_test),
            "selection_metric": PRIMARY_METRIC,
            "tie_breakers": TIE_BREAKERS,
        },
        out_dir / "ann_histories.json",
    )
    return table


def select_best(table: pd.DataFrame) -> Dict[str, object]:
    """Pick the operational model using validation metrics only.

    Primary key: validation F1 of the failure class (configuration
    ``ann.selection.primary_metric``). Tie-breakers: validation recall, then
    validation accuracy, then lowest validation loss, then fewest parameters.
    The accuracy-leading model is returned alongside so the two selections can
    be compared explicitly.
    """
    ordered = _selection_order(table).reset_index(drop=True)
    best = ordered.iloc[0]
    accuracy_ordered = table.sort_values(
        by=["val_accuracy", "best_val_loss", "n_parameters"],
        ascending=[False, True, True],
    ).reset_index(drop=True)
    accuracy_best = accuracy_ordered.iloc[0]

    def _describe(row: pd.Series) -> Dict[str, object]:
        return {
            "architecture": str(row["architecture"]),
            "learning_rate": float(row["learning_rate"]),
            "strategy": str(row["strategy"]),
            "n_parameters": int(row["n_parameters"]),
            "val_accuracy": float(row["val_accuracy"]),
            "val_precision": float(row.get("val_precision", float("nan"))),
            "val_recall": float(row["val_recall"]),
            "val_f1": float(row["val_f1"]),
            "val_roc_auc": float(row.get("val_roc_auc", float("nan"))),
            "best_val_loss": float(row["best_val_loss"]),
            "epochs_run": int(row["epochs_run"]),
        }

    return {
        **_describe(best),
        "selection_basis": (
            f"validation {PRIMARY_METRIC} (desc), then "
            + ", then ".join(TIE_BREAKERS)
            + ", then parameter count (asc); validation only"
        ),
        "criterion": {
            "primary_metric": PRIMARY_METRIC,
            "tie_breakers": TIE_BREAKERS,
            "rationale": _SELECTION.get("rationale", ""),
        },
        "accuracy_leading": _describe(accuracy_best),
    }


def format_comparison_table(table: pd.DataFrame) -> pd.DataFrame:
    """Select and rename the report columns required by section 4.6.

    Test columns are included only when the table was produced by a run that
    deliberately evaluated the test split; the development table therefore
    contains training/validation information only.
    """
    columns = {
        "architecture": "Architecture",
        "learning_rate": "Learning rate",
        "n_parameters": "Parameters",
        "train_accuracy": "Train acc.",
        "val_accuracy": "Val acc.",
        "val_precision": "Val precision",
        "val_recall": "Val recall",
        "val_f1": "Val F1",
        "val_roc_auc": "Val ROC-AUC",
        "best_val_loss": "Val loss",
        "epochs_run": "Epochs",
        "test_accuracy": "Test acc.",
        "test_precision": "Test precision",
        "test_recall": "Test recall",
        "test_f1": "Test F1",
        "test_roc_auc": "Test ROC-AUC",
        "training_time_seconds": "Train time (s)",
    }
    available = [c for c in columns if c in table.columns]
    report = table[available].rename(columns=columns).copy()
    if "Train time (s)" in report.columns:
        report["Train time (s)"] = report["Train time (s)"].round(2)
    for column in report.columns:
        if report[column].dtype.kind == "f":
            report[column] = report[column].round(4)
    return report
