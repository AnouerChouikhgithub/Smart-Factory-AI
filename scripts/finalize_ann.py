"""Resume the ANN pipeline from an existing experiment table.

Useful when the 9 experiments have already been executed: this reruns only the
deterministic preprocessing, then the model selection, final test evaluation,
demonstration and artifact persistence.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from src.ann.evaluate import final_evaluation  # noqa: E402
from src.ann.experiments import format_comparison_table, select_best  # noqa: E402
from src.config import CFG, DIRS, SEED, ensure_dirs, save_json, set_global_seeds  # noqa: E402
from src.data.load_ann_data import download_dataset  # noqa: E402
from src.preprocessing.ann_preprocessing import (  # noqa: E402
    clean_dataset,
    prepare,
    save_splits,
    split_dataset,
)


def main() -> None:
    ensure_dirs()
    set_global_seeds(SEED)

    experiments = pd.read_csv(DIRS["results_ann"] / "ann_experiments.csv")
    print(f"Loaded {len(experiments)} experiments from ann_experiments.csv")

    cleaned, _ = clean_dataset(download_dataset())
    splits = split_dataset(cleaned, seed=SEED)
    save_splits(splits, DIRS["data_processed"] / "ann_splits")
    prepared = prepare(splits)
    save_json(prepared.describe(), DIRS["results_ann"] / "splits_overview.json")

    tables_dir = DIRS["results_ann"] / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    format_comparison_table(experiments).to_csv(
        tables_dir / "ann_experiment_summary.csv", index=False
    )

    best = select_best(experiments)
    save_json(best, DIRS["results_ann"] / "selected_model.json")
    print(
        f"Selected by validation ({best['selection_basis']}): "
        f"{best['architecture']} / lr={best['learning_rate']} / "
        f"val F1={best['val_f1']:.4f} / val acc={best['val_accuracy']:.4f}"
    )

    summary = final_evaluation(prepared, experiments, seed=SEED)
    print(f"Decision threshold (validation only): {summary['decision_threshold']:.2f}")
    print(f"Test metrics: {summary['test_metrics']}")
    print(f"Demonstration: {summary['demonstration']}")
    print("ANN finalization complete.")


if __name__ == "__main__":
    main()
