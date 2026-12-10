"""Verify every quantitative claim made on the slides against `results/`.

Each check prints PASS / FAIL with the exact artifact value, so the final report
can cite source + verification for every number. Exit code 1 if anything fails.

Run:  .venv/Scripts/python.exe presentation/build/verify_claims.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FAILS: list[str] = []
ROWS: list[tuple[str, str, str, str]] = []


def j(rel: str):
    with open(ROOT / rel, encoding="utf-8") as fh:
        return json.load(fh)


def check(cid: str, claim: str, source: str, actual, expected, tol: float = 0.0) -> None:
    if isinstance(expected, float):
        ok = isinstance(actual, (int, float)) and abs(float(actual) - expected) <= tol
    else:
        ok = actual == expected
    status = "PASS" if ok else "FAIL"
    if not ok:
        FAILS.append(f"{cid}: expected {expected!r}, artifact has {actual!r}")
    ROWS.append((cid, claim, source, f"{actual!r}  [{status}]"))


ann = j("results/ann/final_evaluation.json")
t = ann["test_metrics"]
cm = t["confusion_matrix"]
sel = ann["selected_configuration"]
ds = j("results/ann/dataset_overview.json")
splits = j("results/ann/splits_overview.json")
thr = j("results/ann/threshold_optimization.json")
imb = j("results/ann/imbalance_strategy.json")
demo = j("results/ann/validation_prediction.json")
with open(ROOT / "results/ann/ann_experiments.csv", newline="", encoding="utf-8") as fh:
    runs = list(csv.DictReader(fh))

# ---- Module A: dataset ----------------------------------------------------- #
check("A1", "10,000 observations", "dataset_overview.json:n_samples", ds["n_samples"], 10000)
check("A2", "14 original columns", "dataset_overview.json:n_columns", ds["n_columns"], 14)
check("A3", "6 predictive features (Type + 5 sensors)",
      "dataset_overview.json:feature_columns", len(ds["feature_columns"]), 6)
check("A3b", "8 network inputs after one-hot Type", "splits_overview.json:input_dim",
      splits["input_dim"], 8)
check("A3c", "no missing values, no duplicate rows", "dataset_overview.json",
      (sum(ds["missing_values"].values()), ds["duplicated_rows"]), (0, 0))
check("A4", "339 failure observations", "dataset_overview.json:target_distribution.1",
      int(ds["target_distribution"]["1"]), 339)
check("A5", "3.39 % failure rate", "dataset_overview.json:target_distribution",
      round(339 / 10000 * 100, 2), 3.39, 0.005)
check("A6", "70 / 15 / 15 rows (7000 / 1500 / 1500)", "splits_overview.json:shapes",
      tuple(splits["shapes"][k][0] for k in ("train", "validation", "test")), (7000, 1500, 1500))
for split, expected_rate in (("train", 3.386), ("validation", 3.4), ("test", 3.4)):
    check(f"A6-{split}", f"stratified {split} positive rate",
          f"splits_overview.json:positive_rate.{split}",
          round(splits["positive_rate"][split] * 100, 2), expected_rate, 0.01)
check("A6b", "51 failures in validation and in test", "splits_overview.json:positive_rate",
      (round(splits["positive_rate"]["validation"] * 1500), round(splits["positive_rate"]["test"] * 1500)),
      (51, 51))

# ---- Module A: experiments ------------------------------------------------- #
check("A7", "nine runs (3 sizes x 3 learning rates)", "ann_experiments.csv:rows", len(runs), 9)
params = sorted({int(r["n_parameters"]) for r in runs})
check("A8", "capacity range 161 / 2,689 / 11,521", "ann_experiments.csv:n_parameters",
      params, [161, 2689, 11521])
accs = [float(r["val_accuracy"]) for r in runs]
check("A9", "validation accuracy spread 0.9700 - 0.9807", "ann_experiments.csv:val_accuracy",
      (round(min(accs), 4), round(max(accs), 4)), (0.97, 0.9807), 0.0006)
check("A10", "70x capacity range", "ann_experiments.csv:n_parameters",
      round(11521 / 161, 1), 71.6, 0.1)
check("A11", "selected architecture MEDIUM", "final_evaluation.json:selected_configuration.architecture",
      sel.get("architecture"), "MEDIUM")
check("A12", "selected learning rate 0.01", "final_evaluation.json:selected_configuration.learning_rate",
      float(sel.get("learning_rate")), 0.01)
check("A13", "selected model 2,689 parameters", "final_evaluation.json:selected_configuration.n_parameters",
      int(sel.get("n_parameters")), 2689)
check("A14", "selection metric validation F1 0.6742",
      "final_evaluation.json:selected_configuration.val_f1", round(float(sel.get("val_f1")), 4), 0.6742, 0.0001)
check("A15", "decision threshold 0.33", "threshold_optimization.json:selected_threshold",
      thr["selected_threshold"], 0.33)
check("A16", "test recall at threshold 0.5", "final_evaluation.json:test_metrics_at_0_5.recall",
      round(ann["test_metrics_at_0_5"]["recall"] * 100, 1), 39.2, 0.05)
check("A17", "test recall at threshold 0.33", "final_evaluation.json:test_metrics.recall",
      round(ann["test_metrics"]["recall"] * 100, 1), 45.1, 0.05)
check("A17b", "validation recall at 0.33 (selection only)",
      "final_evaluation.json:validation_metrics.recall",
      round(ann["validation_metrics"]["recall"] * 100, 1), 66.7, 0.05)
check("A17c", "threshold search over 91 candidates on validation only",
      "threshold_optimization.json:search_space",
      (thr["search_space"]["n_candidates"], thr["search_space"]["n_validation_failures"]), (91, 51))

# ---- Module A: test results ------------------------------------------------ #
check("A18", "test accuracy 97.60 %", "final_evaluation.json:test_metrics.accuracy",
      round(t["accuracy"] * 100, 2), 97.60, 0.005)
check("A19", "test precision 74.19 %", "final_evaluation.json:test_metrics.precision",
      round(t["precision"] * 100, 2), 74.19, 0.005)
check("A20", "test recall 45.10 %", "final_evaluation.json:test_metrics.recall",
      round(t["recall"] * 100, 2), 45.10, 0.005)
check("A21", "test F1 56.10 %", "final_evaluation.json:test_metrics.f1",
      round(t["f1"] * 100, 2), 56.10, 0.005)
check("A22", "test ROC-AUC 96.65 %", "final_evaluation.json:test_metrics.roc_auc",
      round(t["roc_auc"] * 100, 2), 96.65, 0.005)
check("A23", "TN 1441", "final_evaluation.json:confusion_matrix.tn", cm["tn"], 1441)
check("A24", "FP 8", "final_evaluation.json:confusion_matrix.fp", cm["fp"], 8)
check("A25", "FN 28", "final_evaluation.json:confusion_matrix.fn", cm["fn"], 28)
check("A26", "TP 23", "final_evaluation.json:confusion_matrix.tp", cm["tp"], 23)
check("A27", "51 actual failures in test", "confusion_matrix fn + tp", cm["fn"] + cm["tp"], 51)
check("A28", "test set 1,500 rows", "confusion_matrix total", sum(cm.values()), 1500)
check("A29", "truth share of non-failures 96.6 %",
      "confusion_matrix", round((cm["tn"] + cm["fp"]) / 1500 * 100, 1), 96.6, 0.05)

# ---- Module A: validation example ----------------------------------------- #
raw = demo["raw_feature_values"]
check("A30", "UDI 5,062", "validation_prediction.json:UDI", demo["UDI"], 5062)
check("A31", "P(failure) 0.976", "validation_prediction.json:probability_failure",
      round(demo["probability_failure"], 3), 0.976, 0.0006)
check("A32", "torque 62.5 Nm", "validation_prediction.json:Torque [Nm]",
      round(raw["Torque [Nm]"], 1), 62.5, 0.05)
check("A33", "tool wear 200 min", "validation_prediction.json:Tool wear [min]",
      round(raw["Tool wear [min]"], 0), 200, 0.5)
check("A34", "process temperature 312.9 K", "validation_prediction.json:Process temperature [K]",
      round(raw["Process temperature [K]"], 1), 312.9, 0.05)

# ---- Module A: imbalance study -------------------------------------------- #
f1 = {r["strategy"]: round(r["val_f1"], 4) for r in imb["comparison"]}
check("A35", "validation F1 no augmentation 0.6531", "imbalance_strategy.json:none.val_f1",
      f1["none"], 0.6531, 0.0001)
check("A36", "validation F1 class weights 0.6190", "imbalance_strategy.json:class_weight.val_f1",
      f1["class_weight"], 0.6190, 0.0001)
check("A37", "validation F1 oversampling 0.5797", "imbalance_strategy.json:random_oversampling.val_f1",
      f1["random_oversampling"], 0.5797, 0.0001)

# ---- Module B: dataset ---------------------------------------------------- #
gen = j("results/rnn/dataset_generation.json")
comp = {c["model"]: c for c in j("results/rnn/model_comparison.json")["comparison"]}
win = j("results/rnn/window_experiments.json")
common = j("results/rnn/common_target_window_experiments.json")
meta = j("results/rnn/windowing_metadata.json")
text = json.dumps(gen)
check("B1", "6,000 synthetic readings", "model_comparison/windowing metadata",
      meta["split_lengths"]["train"] + meta["split_lengths"]["validation"] + meta["split_lengths"]["test"], 6000)
check("B2", "10-minute sampling", "windowing_metadata.json:horizon.minutes",
      meta["horizon"]["minutes"], 10)
check("B3", "window 48 readings = 8 h", "windowing_metadata.json:history_duration.hours",
      meta["history_duration"]["hours"], 8.0)
check("B4", "training-only normalisation mean 22.05", "windowing_metadata.json:normalization.mean",
      round(meta["normalization"]["mean"], 2), 22.05, 0.005)
check("B5", "training-only normalisation std 4.40", "windowing_metadata.json:normalization.std",
      round(meta["normalization"]["std"], 2), 4.40, 0.005)
check("B6", "chronological split 4200 / 900 / 900", "windowing_metadata.json:split_lengths",
      (meta["split_lengths"]["train"], meta["split_lengths"]["validation"], meta["split_lengths"]["test"]),
      (4200, 900, 900))

# ---- Module B: results ---------------------------------------------------- #
check("B7", "naive MAE 0.7264 C", "model_comparison.json:Naive.test_mae_celsius",
      round(comp["Naive"]["test_mae_celsius"], 4), 0.7264, 0.00005)
check("B8", "MLP MAE 0.5689 C", "model_comparison.json:MLP.test_mae_celsius",
      round(comp["MLP"]["test_mae_celsius"], 4), 0.5689, 0.00005)
check("B9", "SimpleRNN MAE 0.5551 C", "model_comparison.json:SimpleRNN.test_mae_celsius",
      round(comp["SimpleRNN"]["test_mae_celsius"], 4), 0.5551, 0.00005)
check("B10", "LSTM MAE 0.5226 C", "model_comparison.json:LSTM.test_mae_celsius",
      round(comp["LSTM"]["test_mae_celsius"], 4), 0.5226, 0.00005)
check("B11", "LSTM improvement over naive 28 %",
      "model_comparison.json", round((1 - comp["LSTM"]["test_mae_celsius"] / comp["Naive"]["test_mae_celsius"]) * 100, 1),
      28.1, 0.15)
check("B12", "MLP 3,201 parameters", "model_comparison.json:MLP.parameters",
      int(comp["MLP"]["parameters"]), 3201)
check("B13", "SimpleRNN 1,121 parameters", "model_comparison.json:SimpleRNN.parameters",
      int(comp["SimpleRNN"]["parameters"]), 1121)
check("B14", "LSTM 4,385 parameters", "model_comparison.json:LSTM.parameters",
      int(comp["LSTM"]["parameters"]), 4385)
check("B15", "window study windows 6 / 48 / 144", "window_experiments.json:windows",
      win["windows"], [6, 48, 144])
targets = {int(k.split("_w")[1]): v["n_test_samples"] for k, v in win["results"].items() if k.startswith("LSTM_w")}
check("B16", "targets 894 / 852 / 756", "window_experiments.json:n_test_samples",
      (targets[6], targets[48], targets[144]), (894, 852, 756))

# ---- Module B: common-target fairness check ------------------------------- #
rows = common["table"]
n_samples = common["common_target_range"]["n_samples"]
check("B17", "756 common targets", "common_target_window_experiments.json:common_target_range",
      n_samples, 756)
check("B18", "common range 5244-5999", "common_target_window_experiments.json:common_target_range",
      (common["common_target_range"]["start_index"], common["common_target_range"]["end_index"]), (5244, 5999))
naive = next(r["test_mae_celsius"] for r in rows if r["model"] == "Naive")
check("B19", "common-target naive 0.7281 C", "common_target_window_experiments.json:table",
      round(naive, 4), 0.7281, 0.00006)
for w, exp in ((6, 0.6497), (48, 0.5265), (144, 0.5338)):
    v = next(r["test_mae_celsius"] for r in rows if r["model"] == "LSTM" and r["window"] == w)
    check(f"B20-w{w}", f"common-target LSTM window {w} = {exp} C",
          "common_target_window_experiments.json:table", round(v, 4), exp, 0.00006)

# ---- Report --------------------------------------------------------------- #
print("| ID | Claim on slide | Source artifact | Artifact value |")
print("|---|---|---|---|")
for cid, claim, source, actual in ROWS:
    print(f"| {cid} | {claim} | `{source}` | {actual} |")
print()
print(f"{len(ROWS)} checks, {len(FAILS)} failures")
if FAILS:
    for f in FAILS:
        print("  FAIL:", f)
    sys.exit(1)
print("ALL_CLAIMS_VERIFIED")
