"""End-to-end ANN pipeline (Part 1).

Usage
-----
    python scripts/run_ann_pipeline.py

Produces:
* data/processed/ann_splits/{train,val,test}.csv
* results/ann/ann_experiments.csv            (9 experiments, validation only)
* results/ann/threshold_optimization.{csv,json} (validation-only threshold)
* results/ann/imbalance_strategy*.{csv,json}
* results/ann/tables/*.csv                   (report-ready tables)
* results/ann/figures/*.png
* models/ann/{best_ann_model.keras, preprocessor.joblib, *.json}
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from src.ann.evaluate import final_evaluation  # noqa: E402
from src.ann.experiments import (  # noqa: E402
    format_comparison_table,
    run_imbalance_study,
    run_learning_rate_grid,
    select_best,
)
from src.config import CFG, DIRS, SEED, ensure_dirs, save_json, set_global_seeds  # noqa: E402
from src.data.load_ann_data import (  # noqa: E402
    dataset_overview,
    download_dataset,
    select_features,
)
from src.evaluation.plots import (  # noqa: E402
    plot_categorical,
    plot_correlation_matrix,
    plot_missing_heatmap,
    plot_numeric_distributions,
    plot_outliers,
    plot_target_balance,
)
from src.preprocessing.ann_preprocessing import (  # noqa: E402
    clean_dataset,
    prepare,
    save_splits,
    split_dataset,
)

OVERVIEW_COLUMNS = [
    "n_samples",
    "n_columns",
    "missing_values",
    "duplicated_rows",
    "target",
    "target_distribution",
    "feature_columns",
]


def main() -> None:
    ensure_dirs()
    set_global_seeds(SEED)

    print("[1/8] Acquiring the official AI4I 2020 dataset ...")
    raw = download_dataset()

    print("[2/8] Exploratory data analysis and figures ...")
    overview = dataset_overview(raw)
    save_json(overview, DIRS["results_ann"] / "dataset_overview.json")

    numerical = CFG["ann"]["numerical_features"]
    target = CFG["ann"]["target"]
    plot_numeric_distributions(raw, numerical)
    plot_categorical(raw)
    plot_target_balance(raw, target)
    plot_correlation_matrix(raw, numerical, target)
    plot_outliers(raw, numerical)
    plot_missing_heatmap(raw)

    cleaned, cleaning_report = clean_dataset(raw)
    save_json(cleaning_report, DIRS["results_ann"] / "cleaning_report.json")
    print(f"      cleaning: {cleaning_report}")

    print("[3/8] Stratified 70/15/15 split + train-only preprocessing ...")
    splits = split_dataset(cleaned, seed=SEED)
    save_splits(splits, DIRS["data_processed"] / "ann_splits")
    prepared = prepare(splits)
    save_json(prepared.describe(), DIRS["results_ann"] / "splits_overview.json")
    print(f"      input dimension after encoding: {prepared.input_dim}")

    print("[4/8] Imbalance study (none / class_weight / random_oversampling) ...")
    imbalance = run_imbalance_study(prepared, seed=SEED)
    strategy = imbalance["selected_strategy"]
    print(f"      selected strategy (validation only): {strategy}")

    print("[5/8] Running 3 architectures x 3 learning rates = 9 experiments "
          "(validation only, no test access) ...")
    experiments = run_learning_rate_grid(
        prepared, strategy=strategy, seed=SEED, calculate_test=False
    )
    tables_dir = DIRS["results_ann"] / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    report = format_comparison_table(experiments)
    report.to_csv(tables_dir / "ann_experiment_summary.csv", index=False)
    print(report.to_string(index=False))

    print("[6/8] Selecting the operational model on validation metrics "
          f"({CFG['ann']['selection']['primary_metric']}) ...")
    best = select_best(experiments)
    save_json(best, DIRS["results_ann"] / "selected_model.json")
    print(
        f"      selected  = {best['architecture']} / lr={best['learning_rate']} "
        f"/ val F1={best['val_f1']:.4f} / val acc={best['val_accuracy']:.4f}"
    )
    accurate = best["accuracy_leading"]
    print(
        f"      accuracy-leader = {accurate['architecture']} / lr={accurate['learning_rate']} "
        f"/ val acc={accurate['val_accuracy']:.4f} / val F1={accurate['val_f1']:.4f}"
    )

    print("[7/8] Phase 2: retrain selected model, choose the threshold on "
          "validation predictions ...")
    print("[8/8] Phase 2: single final test evaluation, demonstration, persistence ...")
    summary = final_evaluation(prepared, experiments, seed=SEED)
    print(f"      test metrics: {summary['test_metrics']}")
    demo = summary["demonstration"]
    print(
        f"      validation demo: UDI={demo['UDI']} truth={demo['ground_truth_label']} "
        f"pred={demo['predicted_label']} p(failure)={demo['probability_failure']:.4f}"
    )
    print("\nANN pipeline complete.")


if __name__ == "__main__":
    main()
