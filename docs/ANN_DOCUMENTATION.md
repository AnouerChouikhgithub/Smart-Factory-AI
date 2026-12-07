# ANN — Predictive Maintenance Module

Binary classification of `Machine failure` on the AI4I 2020 dataset. The
reasoning behind each choice is in [`METHODOLOGY.md`](METHODOLOGY.md); the full
reference is [`TECHNICAL_DOCUMENTATION.md`](TECHNICAL_DOCUMENTATION.md) §3–§9.
Numbers below are read from `results/ann/*`.

---

## 1. Pipeline

```
data/raw/ai4i2020.csv
   │  clean_dataset          drop duplicates, impute (no-op here)
   │  split_dataset           stratified 70 / 15 / 15, seed 42
   │  prepare                 OneHotEncoder(Type) + StandardScaler(sensors), fit on train only
   ▼
X_train (7000×8)  X_val (1500×8)  X_test (1500×8)
   │
   ├── Phase 1  run_imbalance_study       3 strategies, validation only
   │           run_learning_rate_grid     9 runs (3 architectures × 3 learning rates)
   │           select_best                validation F1 → operational model
   │           optimize_threshold         validation predictions → threshold
   │
   └── Phase 2  final_evaluation          retrain, freeze threshold, evaluate test ONCE,
                                          figures, persistence, metadata
```

Commands: `scripts/run_ann_pipeline.py` (both phases) or
`scripts/finalize_ann.py` (Phase 2 only).

---

## 2. Architectures

All three are dense feed-forward networks: ReLU hidden layers, one sigmoid
output, Adam, binary cross-entropy, batch 32, early stopping on `val_loss`
(patience 15, `min_delta` 1e-4, best weights restored), maximum 300 epochs.

| Name | Layers | Parameters (8 inputs) |
|---|---|---:|
| SMALL | Input → Dense(16, ReLU) → Dense(1, Sigmoid) | 161 |
| MEDIUM | Input → Dense(64, ReLU) → Dense(32, ReLU) → Dense(1, Sigmoid) | 2,689 |
| LARGE | Input → Dense(128, ReLU) → Dense(64, ReLU) → Dense(32, ReLU) → Dense(1, Sigmoid) | 11,521 |

`model.summary()` for all three is printed in
`notebooks/02_ANN_Training.ipynb` §4. Definitions:
`src/ann/models.py` (`ARCHITECTURES`, `build_and_compile`).

---

## 3. Development grid (Phase 1 — no test access)

Nine runs: three architectures × learning rates {0.01, 0.001, 0.0001}, strategy
fixed by the imbalance study (`none`).

Artifacts:

- `results/ann/ann_experiments.csv` — full metrics, **no `test_*` column**;
- `results/ann/tables/ann_experiment_summary.csv` — report-ready table;
- `results/ann/ann_histories.json` — per-epoch curves;
- `results/ann/figures/09_params_vs_val_accuracy.png` — accuracy vs parameters;
- `results/ann/figures/13_experiment_heatmap.png` — grid overview.

The generated table lives in
[`TECHNICAL_DOCUMENTATION.md`](TECHNICAL_DOCUMENTATION.md) §7. Summary of what
it shows:

- validation accuracy spans 0.9700–0.9807 over 161 → 11,521 parameters (70×
  capacity): the task is capacity-limited by its six features, not by model size;
- validation F1 spans 0.4000–0.6742, so F1 does discriminate between
  configurations that accuracy calls identical.

---

## 4. Selection

Criterion (`config.yaml → ann.selection`): validation F1 (desc) → validation
recall (desc) → validation accuracy (desc) → validation loss (asc) → parameter
count (asc). Validation only; test metrics are never computed in this phase.

| Selection | Architecture | LR | Parameters | Val acc. | Val P | Val R | Val F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| Operational (validation F1) | MEDIUM | 0.01 | 2,689 | 0.9807 | 0.7895 | 0.5882 | **0.6742** |
| Accuracy-leading (comparison) | MEDIUM | 0.01 | 2,689 | 0.9807 | 0.7895 | 0.5882 | 0.6742 |

The two rules coincide on this grid. That is stated as a finding, not used as
an argument to keep accuracy: the explicit rule is what would govern a grid
where they diverge, and it is recorded in
`results/ann/selected_model.json` and `models/ann/training_config.json`.

A useful counter-example from the same grid: LARGE / 0.01 has the best
validation ROC-AUC (0.9790) and precision (0.9524) but recall 0.3922 and F1
0.5556 — accuracy- or AUC-only selection would have preferred it.

---

## 5. Imbalance decision

| Strategy | Val acc. | Val precision (1) | Val recall (1) | Val F1 (1) | Train 0 / 1 |
|---|---:|---:|---:|---:|---:|
| `none` | 0.9773 | 0.6809 | 0.6275 | **0.6531** | 6,763 / 237 |
| `class_weight` | 0.9680 | 0.5200 | 0.7647 | 0.6190 | 6,763 / 237 |
| `random_oversampling` | 0.9613 | 0.4598 | 0.7843 | 0.5797 | 6,763 / 6,763 |

Augmentation was evaluated, judged on validation F1, and **not applied**.
Validation and test remain at 1,449 / 51. Before/after distributions:
`results/ann/imbalance_strategy.json`,
`results/ann/figures/07_oversampling_before_after.png`.

---

## 6. Threshold

91 candidates in [0.05, 0.95] (step 0.01, 0.5 included), scored on the selected
model's **validation** probabilities, objective F1, ties by recall → accuracy →
proximity to 0.5.

| Validation threshold | Precision (1) | Recall (1) | F1 (1) | Accuracy | Predicted failures |
|---|---:|---:|---:|---:|---:|
| **0.33** (selected) | 0.7391 | 0.6667 | **0.7010** | 0.9807 | 46 |
| 0.50 | 0.7895 | 0.5882 | 0.6742 | 0.9807 | 38 |

Trace: `results/ann/threshold_optimization.csv` (91 rows) and `.json`.
Stored in `models/ann/training_config.json` (`decision_threshold`,
`threshold_selection.test_set_used = false`).

---

## 7. Final test evaluation (once, at 0.33)

| Threshold | Accuracy | Precision (1) | Recall (1) | F1 (1) | ROC-AUC | Confusion matrix |
|---|---:|---:|---:|---:|---:|---|
| **0.33** (operational) | 0.9760 | 0.7419 | 0.4510 | 0.5610 | 0.9665 | tn 1441, fp 8, fn 28, tp 23 |
| 0.50 (comparability only) | 0.9767 | 0.8333 | 0.3922 | 0.5333 | 0.9665 | tn 1445, fp 4, fn 31, tp 20 |

**Reading the accuracy honestly.** 0.9760 looks excellent and is not. The test
set has 51 failures; the model catches 23 and **misses 28** — it detects 45 % of
the failures that actually occur. Accuracy is high because 1,449 of the 1,500
rows are non-failures and 1,441 of those are correctly classified. A maintenance
team acting on this model would still be surprised by more than half of the
breakdowns. The 0.33 threshold does improve on 0.5 (recall 0.3922 → 0.4510, F1
0.5333 → 0.5610 on the identical model), but the honest summary is "moderate
failure detection at high accuracy", not "97.6 % reliable".

Artifacts: `results/ann/final_evaluation.json`,
`results/ann/final_test_evaluation.txt`,
`results/ann/test_classification_report.json`,
`results/ann/figures/10_confusion_matrix.png`,
`11_roc_curve.png`, `12_probability_distribution.png`.

---

## 8. Validation-instance demonstration

`results/ann/validation_prediction.json` — first true-failure validation row,
scored by the saved model:

| Field | Value |
|---|---|
| Validation index / UDI | 22 / 5,062 |
| Type | L |
| Air / process temperature | 304.0 K / 312.9 K |
| Rotational speed / torque / tool wear | 1,363 rpm / 62.5 Nm / 200 min |
| Ground truth | Failure (1) |
| Predicted | Failure (1), P(failure) = 0.9760, threshold 0.33 |
| Correct | yes |

The encoded/scaled input vector is stored alongside (`model_input_values`), so
the raw-sensor → network-input transformation is auditable. Shown in
`notebooks/03_ANN_Experiments.ipynb` §5.

---

## 9. Persisted artifacts

| Path | Content |
|---|---|
| `models/ann/best_ann_model.keras` | selected model |
| `models/ann/preprocessor.joblib` | fitted `ColumnTransformer` |
| `models/ann/features.json` | feature order, raw columns, exclusions, target encoding |
| `models/ann/training_config.json` | architecture, preprocessing reference, strategy, LR, threshold + rule, selection criterion, seed, validation and test metrics |
| `results/ann/historical/` | archived pre-correction results (not used for selection) |

Reload is verified by `tests/test_ann.py` (round-trip to 1e-6) and by
`scripts/verify_artifacts.py`, which recomputes every test metric from the
persisted split at the recorded threshold.
