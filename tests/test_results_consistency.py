"""Consistency between persisted result tables, metadata and documentation."""
from __future__ import annotations

import pandas as pd
import pytest

from src.config import DIRS, load_json

ANN_TABLE = DIRS["results_ann"] / "tables" / "ann_experiment_summary.csv"
RNN_TABLE = DIRS["results_rnn"] / "model_comparison.csv"
DOC = DIRS["docs"] / "TECHNICAL_DOCUMENTATION.md"


def _require(path):
    if not path.exists():
        pytest.skip(f"{path.name} not produced yet")


def test_ann_summary_matches_source_experiments():
    _require(ANN_TABLE)
    summary = pd.read_csv(ANN_TABLE)
    source = pd.read_csv(DIRS["results_ann"] / "ann_experiments.csv")
    assert len(summary) == len(source) == 9
    merged = summary.merge(
        source,
        left_on=["Architecture", "Learning rate"],
        right_on=["architecture", "learning_rate"],
    )
    assert len(merged) == 9
    pairs = {
        "Val acc.": "val_accuracy",
        "Val precision": "val_precision",
        "Val recall": "val_recall",
        "Val F1": "val_f1",
        "Val loss": "best_val_loss",
    }
    for report_column, source_column in pairs.items():
        assert report_column in merged.columns, report_column
        assert (merged[report_column] - merged[source_column]).abs().max() < 1e-3
    if "Train time (s)" in summary.columns:
        assert (merged["Train time (s)"] - merged["training_time_seconds"]).abs().max() < 0.01


def test_selected_model_metadata_matches_final_evaluation():
    selected = DIRS["results_ann"] / "selected_model.json"
    _require(selected)
    _require(DIRS["results_ann"] / "final_evaluation.json")
    choice = load_json(selected)
    final = load_json(DIRS["results_ann"] / "final_evaluation.json")
    config = final["selected_configuration"]
    assert choice["architecture"] == config["architecture"]
    assert choice["learning_rate"] == config["learning_rate"]
    assert choice["strategy"] == config["strategy"]
    assert final["decision_threshold"] == choice.get(
        "decision_threshold", final["decision_threshold"]
    )


def test_rnn_tables_label_normalised_and_celsius_metrics():
    _require(RNN_TABLE)
    for name in ("model_comparison.csv", "window_experiments.csv", "common_target_window_experiments.csv"):
        path = DIRS["results_rnn"] / name
        _require(path)
        table = pd.read_csv(path)
        for column in ("test_mae", "test_mae_celsius", "mae_scale"):
            assert column in table.columns, (name, column)
        assert table["mae_scale"].str.startswith("normalized").all()
    comparison = pd.read_csv(RNN_TABLE)
    # Celsius MAE derived from the recorded training sigma.
    config = load_json(DIRS["models_rnn"] / "rnn_config.json")
    sigma = float(config["normalization"]["std"])
    assert (
        (comparison["test_mae"] * sigma - comparison["test_mae_celsius"]).abs().max()
        < 1e-6
    )


def test_documentation_tables_are_generated_from_artifacts():
    _require(DOC)
    text = DOC.read_text(encoding="utf-8")
    assert "AUTOGEN" in text
    summary = pd.read_csv(ANN_TABLE)
    # The generated ANN table must reproduce the CSV values in the document.
    for _, row in summary.iterrows():
        marker = f"{row['Val F1']:.4f}"
        assert marker in text, marker


def test_results_manifest_records_provenance():
    manifest = DIRS["results_ann"].parents[0] / "experiment_manifest.json"
    _require(manifest)
    payload = load_json(manifest)
    assert payload["seed"] == 42
    assert payload["generated_at"]
    assert payload["ann"]["development_table"].endswith("ann_experiments.csv")
    assert payload["ann"]["final_evaluation"].endswith("final_evaluation.json")
    assert payload["rnn"]["table"].endswith("model_comparison.csv")
    assert payload["software_versions"]
