"""Final ANN evaluation: threshold selection, one test evaluation, persistence.

Order of operations (and why):

1. the selected configuration is retrained from scratch with the fixed seed;
2. its **validation** probabilities are used to choose the decision threshold
   (``src.ann.threshold``; the test set is not involved);
3. the test split is scored **once**, at the selected threshold, and also at
   the conventional 0.5 purely for comparability with the earlier exploratory
   results;
4. figures, the demonstration and all metadata are persisted.

The saved metadata contains everything required to reuse the model: feature
order, preprocessing artifact, architecture, learning rate, imbalance
strategy, threshold, selection criterion, seed and both metric sets.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import joblib
import numpy as np
import pandas as pd

from src.ann.experiments import select_best
from src.ann.models import describe_architecture
from src.ann.threshold import optimize_threshold
from src.ann.train import run_experiment
from src.config import CFG, DIRS, SEED, save_json
from src.evaluation.metrics import binary_metrics, classification_report_dict
from src.evaluation.plots import (
    plot_ann_experiment_heatmap,
    plot_confusion,
    plot_probability_distribution,
    plot_roc,
    plot_training_curves,
)
from src.preprocessing.ann_preprocessing import (
    PreparedData,
    save_preprocessor,
    save_splits,
)

_ANN = CFG["ann"]


def _validation_demonstration(
    model, prepared: PreparedData, threshold: float
) -> Dict[str, object]:
    """Score one real validation instance with the selected threshold.

    A true-failure sample is preferred because it is the interesting case; if
    the validation split had no failure the first sample is used. Nothing is
    hardcoded: values and scores all come from the data and the trained model.
    """
    val_frame = prepared.splits.val
    y_val = prepared.y_val
    failure_indices = np.flatnonzero(y_val.astype(int) == 1)
    index = int(failure_indices[0]) if failure_indices.size else 0

    x_row = prepared.X_val[index : index + 1]
    probability = float(model.predict(x_row, verbose=0).ravel()[0])
    predicted = int(probability >= threshold)
    truth = int(y_val[index])

    raw = val_frame.iloc[index]
    numeric_features = list(_ANN["numerical_features"])
    processed = {
        name: float(value)
        for name, value in zip(prepared.feature_names, x_row.ravel().tolist())
    }

    return {
        "split": "validation",
        "validation_index": index,
        "UDI": int(raw["UDI"]) if "UDI" in raw.index else None,
        "raw_feature_values": {name: float(raw[name]) for name in numeric_features},
        "categorical_values": {
            name: str(raw[name]) for name in _ANN["categorical_features"]
        },
        "model_input_vector": prepared.feature_names,
        "model_input_values": processed,
        "ground_truth": truth,
        "ground_truth_label": "Failure" if truth == 1 else "No failure",
        "predicted_class": predicted,
        "predicted_label": "Failure" if predicted == 1 else "No failure",
        "probability_no_failure": float(1.0 - probability),
        "probability_failure": probability,
        "decision_threshold": float(threshold),
        "correct": bool(predicted == truth),
        "description": (
            "Real validation instance scored by the selected ANN at the "
            "validation-selected decision threshold. Probabilities and the "
            "prediction are produced by the trained model."
        ),
    }


def final_evaluation(
    prepared: PreparedData,
    experiments: pd.DataFrame,
    seed: int = SEED,
) -> Dict[str, object]:
    """Retrain the selected model, select the threshold, evaluate test once."""
    best = select_best(experiments)
    record = run_experiment(
        prepared,
        architecture=best["architecture"],
        learning_rate=best["learning_rate"],
        strategy=best["strategy"],
        seed=seed,
        calculate_test=False,
    )
    model = record["_model"]
    history = record["_history"]

    prob_val = record["_prob_val"]
    threshold_info = optimize_threshold(
        prepared.y_val,
        prob_val,
        objective=str(_ANN.get("threshold", {}).get("objective", "f1")),
    )
    threshold = float(threshold_info["selected_threshold"])

    # ---- single, final test evaluation (after all choices are frozen) ----
    prob_test = model.predict(prepared.X_test, verbose=0).ravel()
    test_metrics = binary_metrics(prepared.y_test, prob_test, threshold=threshold)
    test_metrics_at_0_5 = binary_metrics(prepared.y_test, prob_test, threshold=0.5)
    val_metrics = binary_metrics(prepared.y_val, prob_val, threshold=threshold)

    # ---------------- figures -------------------------------------------
    plot_training_curves(
        history,
        f"Training curves - {best['architecture']} (lr={best['learning_rate']}, "
        f"{best['strategy']})",
        "08_training_curves_best.png",
    )
    plot_confusion(
        prepared.y_test,
        prob_test,
        threshold=threshold,
        name="10_confusion_matrix.png",
    )
    plot_roc(prepared.y_test, prob_test, test_metrics["roc_auc"])
    plot_probability_distribution(
        prepared.y_test, prob_test, threshold=threshold,
        name="12_probability_distribution.png",
    )
    plot_ann_experiment_heatmap(experiments)

    # ---------------- persistence ---------------------------------------
    model_dir = DIRS["models_ann"]
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "best_ann_model.keras"
    model.save(model_path)

    preprocessor_path = model_dir / "preprocessor.joblib"
    save_preprocessor(prepared.preprocessor, preprocessor_path)

    save_splits(prepared.splits, DIRS["data_processed"] / "ann_splits")

    save_json(
        {
            "features": prepared.feature_names,
            "feature_order": prepared.feature_names,
            "raw_input_columns": list(_ANN["categorical_features"])
            + list(_ANN["numerical_features"]),
            "categorical_features": _ANN["categorical_features"],
            "numerical_features": _ANN["numerical_features"],
            "excluded_columns": _ANN["excluded_columns"],
            "target": _ANN["target"],
            "target_encoding": {"0": "No failure", "1": "Failure"},
        },
        model_dir / "features.json",
    )

    # Threshold optimisation trace (validation only).
    pd.DataFrame(threshold_info["candidates"]).to_csv(
        DIRS["results_ann"] / "threshold_optimization.csv", index=False
    )
    save_json(
        {k: v for k, v in threshold_info.items() if k != "candidates"},
        DIRS["results_ann"] / "threshold_optimization.json",
    )

    preprocessing_metadata = {
        "pipeline": "sklearn ColumnTransformer",
        "categorical": "OneHotEncoder(handle_unknown='ignore')",
        "numerical": "StandardScaler",
        "fitted_on": "training split only",
        "artifact": str(preprocessor_path.relative_to(DIRS["models_ann"].parents[1])),
        "feature_order": prepared.feature_names,
        "raw_input_columns": list(_ANN["categorical_features"])
        + list(_ANN["numerical_features"]),
    }

    selection_metadata = {
        "criterion": best["criterion"],
        "selection_basis": best["selection_basis"],
        "selected_configuration": {
            "architecture": best["architecture"],
            "learning_rate": best["learning_rate"],
            "strategy": best["strategy"],
            "n_parameters": best["n_parameters"],
        },
        "accuracy_leading_configuration": best["accuracy_leading"],
        "test_set_used_for_selection": False,
    }

    save_json(
        {
            "selected_configuration": best,
            "architecture_description": describe_architecture(best["architecture"]),
            "imbalance_strategy": best["strategy"],
            "class_distribution": {
                "train_original": {
                    "0": int((prepared.y_train == 0).sum()),
                    "1": int((prepared.y_train == 1).sum()),
                },
                "validation": {
                    "0": int((prepared.y_val == 0).sum()),
                    "1": int((prepared.y_val == 1).sum()),
                },
                "test": {
                    "0": int((prepared.y_test == 0).sum()),
                    "1": int((prepared.y_test == 1).sum()),
                },
            },
            "feature_order": prepared.feature_names,
            "preprocessing": preprocessing_metadata,
            "selection": selection_metadata,
            "decision_threshold": threshold,
            "threshold_selection": {
                "objective": threshold_info["objective"],
                "rule": threshold_info["rule"],
                "search_space": threshold_info["search_space"],
                "source": "results/ann/threshold_optimization.json",
                "test_set_used": False,
            },
            "optimizer": _ANN["optimizer"],
            "loss": _ANN["loss"],
            "batch_size": int(_ANN["batch_size"]),
            "max_epochs": int(_ANN["max_epochs"]),
            "early_stopping": {
                "monitor": _ANN["early_stopping_monitor"],
                "patience": int(_ANN["early_stopping_patience"]),
                "min_delta": float(_ANN["early_stopping_min_delta"]),
            },
            "epochs_run": int(record["epochs_run"]),
            "training_time_seconds": float(record["training_time_seconds"]),
            "seed": seed,
            "test_metrics": test_metrics,
            "test_metrics_at_0_5": test_metrics_at_0_5,
            "validation_metrics": val_metrics,
        },
        model_dir / "training_config.json",
    )

    demonstration = _validation_demonstration(model, prepared, threshold)
    save_json(demonstration, DIRS["results_ann"] / "validation_prediction.json")

    report = classification_report_dict(prepared.y_test, prob_test, threshold=threshold)
    save_json(report, DIRS["results_ann"] / "test_classification_report.json")

    # Human-readable text report (also convenient for the paper appendix).
    text = (
        f"Final ANN evaluation - {best['architecture']} / lr={best['learning_rate']} / "
        f"strategy={best['strategy']}\n"
        f"selection criterion: {best['selection_basis']}\n"
        f"decision threshold (validation-selected): {threshold:.2f}\n"
        f"parameters: {record['n_parameters']:,}\n"
        f"epochs run: {record['epochs_run']} (best epoch {record['best_epoch']})\n"
        f"training time: {record['training_time_seconds']:.2f} s\n\n"
        f"Test metrics at the selected threshold {threshold:.2f}\n"
        f"  Test accuracy    : {test_metrics['accuracy']:.4f}\n"
        f"  Test precision(1): {test_metrics['precision']:.4f}\n"
        f"  Test recall(1)   : {test_metrics['recall']:.4f}\n"
        f"  Test F1(1)       : {test_metrics['f1']:.4f}\n"
        f"  Test ROC-AUC     : {test_metrics['roc_auc']}\n"
        f"  Confusion matrix : {test_metrics['confusion_matrix']}\n\n"
        f"Test metrics at the conventional 0.5 threshold (comparability only)\n"
        f"  Test accuracy    : {test_metrics_at_0_5['accuracy']:.4f}\n"
        f"  Test precision(1): {test_metrics_at_0_5['precision']:.4f}\n"
        f"  Test recall(1)   : {test_metrics_at_0_5['recall']:.4f}\n"
        f"  Test F1(1)       : {test_metrics_at_0_5['f1']:.4f}\n"
        f"  Confusion matrix : {test_metrics_at_0_5['confusion_matrix']}\n"
    )
    (DIRS["results_ann"] / "final_test_evaluation.txt").write_text(text, encoding="utf-8")

    summary = {
        "selected_configuration": best,
        "decision_threshold": threshold,
        "threshold_selection": {
            k: v for k, v in threshold_info.items() if k != "candidates"
        },
        "n_parameters": int(record["n_parameters"]),
        "epochs_run": int(record["epochs_run"]),
        "best_epoch": int(record["best_epoch"]),
        "training_time_seconds": float(record["training_time_seconds"]),
        "test_metrics": test_metrics,
        "test_metrics_at_0_5": test_metrics_at_0_5,
        "validation_metrics": val_metrics,
        "demonstration": demonstration,
        "artifacts": {
            "model": str(model_path.relative_to(DIRS["models_ann"].parents[1])),
            "preprocessor": str(preprocessor_path.relative_to(DIRS["models_ann"].parents[1])),
            "metadata": str(
                (model_dir / "training_config.json").relative_to(
                    DIRS["models_ann"].parents[1]
                )
            ),
        },
    }
    save_json(summary, DIRS["results_ann"] / "final_evaluation.json")
    return summary


def load_saved_model(model_path: Optional[Path] = None):
    """Reload the persisted ANN (used by tests and the reload check)."""
    import keras

    target = model_path or (DIRS["models_ann"] / "best_ann_model.keras")
    return keras.models.load_model(target)


def load_saved_preprocessor(preprocessor_path: Optional[Path] = None):
    target = preprocessor_path or (DIRS["models_ann"] / "preprocessor.joblib")
    return joblib.load(target)
