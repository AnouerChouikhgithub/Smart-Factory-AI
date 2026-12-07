# Smart Factory AI — Technical Documentation
## ANN Predictive Maintenance & RNN Temperature Forecasting

> Every number in this document was produced by executing the code in this
> repository. The corresponding raw artifacts are cited next to each table.
> Nothing here is estimated, hardcoded or illustrative.

---

## 1. Project architecture

```
Smart-Factory-AI/
├── config.yaml                     # single source of truth (seeds, splits, hyperparameters)
├── requirements.txt
├── data/
│   ├── raw/ai4i2020.csv            # genuine UCI dataset (10,000 x 14)
│   ├── processed/ann_splits/       # persisted train / val / test membership
│   └── generated/temperature_series.csv
├── notebooks/                      # 6 academic notebooks (all executed)
├── src/
│   ├── config.py                   # paths, YAML config, global seeding, JSON IO
│   ├── data/
│   │   ├── load_ann_data.py        # download, overview, feature selection
│   │   └── temperature.py          # professor's generator (verbatim)
│   ├── preprocessing/
│   │   ├── ann_preprocessing.py    # cleaning, stratified split, encoder+scaler, resampling
│   │   └── rnn_preprocessing.py    # chronological split, normalisation, fenetrer, baseline
│   ├── ann/{models,train,experiments,evaluate}.py
│   ├── rnn/{models,train,experiments}.py
│   └── evaluation/{metrics,plots}.py
├── scripts/                        # pipeline + notebook + finalize entry points
├── models/{ann,rnn}/               # persisted .keras models and preprocessing artifacts
├── results/{ann,rnn}/              # CSV / JSON tables + figures
├── tests/                          # 80 automated tests
└── docs/
```

**Design rule.** Notebooks contain no training logic: they import the modules in
`src/` and display results. Consequently a number shown in a notebook is the
same number produced by the command-line pipeline — there is one implementation
of each experiment.

---

## 2. Dataset sources

### 2.1 ANN — AI4I 2020 Predictive Maintenance Dataset

| Property | Value |
|---|---|
| Source | UCI Machine Learning Repository, dataset ID 601 |
| URL | https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset |
| Samples | 10,000 |
| Columns | 14 |
| Input features used | 6 (one categorical, five numerical) → 8 after one-hot encoding |
| Target | `Machine failure` (binary) |
| Failures | 339 (3.39 %), no failure 9,661 (96.61 %) |
| Missing values | 0 |
| Duplicate rows | 0 |

The archive is downloaded by `src/data/load_ann_data.py` and the **original CSV
is stored unmodified** under `data/raw/ai4i2020.csv`.

### 2.2 RNN — generated IoT temperature series

Generated with the formula prescribed by the subject (§8 below). 6,000
measurements, one every 10 minutes (144/day), daily + weekly cycles + Gaussian
noise. Saved to `data/generated/temperature_series.csv`.

---

## 3. Feature selection and its justification

Selected inputs: `Type` (categorical), `Air temperature [K]`,
`Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`,
`Tool wear [min]`.

Excluded columns and reasons:

| Column | Reason for exclusion |
|---|---|
| `UDI` | Row identifier, no physical meaning |
| `Product ID` | Serial identifier, high cardinality, no physical meaning |
| `TWF`, `HDF`, `PWF`, `OSF`, `RNF` | Failure-mode labels: they encode *whether and why* a failure occurred → **target leakage** |
| `Machine failure` | The target itself |

No other column was silently removed. The list lives in `config.yaml`
(`ann.excluded_columns`) and `src/data/load_ann_data.py:select_features` raises
an error if a configured feature appears in the excluded set.

---

## 4. Preprocessing methodology

1. **Cleaning.** Missing values (numeric → median, categorical → mode) and exact
   duplicates are handled by `clean_dataset`. On this dataset both are verified
   no-ops (0 missing, 0 duplicates) and the counts are stored in
   `results/ann/cleaning_report.json`.
2. **Split.** Two-stage **stratified** split giving exactly 70 / 15 / 15:
   train 7,000 · validation 1,500 · test 1,500. Membership is persisted to
   `data/processed/ann_splits/{train,val,test}.csv`.
3. **Encoding & scaling.** One-hot encoding for `Type`, `StandardScaler` for the
   five physical variables, combined in a `ColumnTransformer` **fitted on the
   training split only** (`prepared.X_train` mean ≈ 0, std ≈ 1; validation and
   test are only transformed). A test verifies that the stored scaler
   parameters equal the training means, not the dataset means.
4. **No leakage.** The scaler/encoder are pickled with the model
   (`models/ann/preprocessor.joblib`) so inference uses the exact same
   transformation.

---

## 5. Class imbalance: analysis and decision

The positive rate is 3.39 %, so the "always predict no failure" baseline already
reaches 96.6 % accuracy — accuracy alone is therefore not a decision criterion.
Three strategies were compared under identical settings (MEDIUM architecture,
lr = 0.001, same seeds), scored on the **validation** set:

<!-- AUTOGEN:ann_imbalance -->
| Strategy | Val acc. | Val precision (1) | Val recall (1) | Val F1 (1) | Val ROC-AUC | Train class 0 | Train class 1 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| none | 0.9773 | 0.6809 | 0.6275 | **0.6531** | 0.9763 | 6763 | 237 |
| class_weight | 0.9680 | 0.5200 | 0.7647 | 0.6190 | 0.9763 | 6763 | 237 |
| random_oversampling | 0.9613 | 0.4598 | 0.7843 | 0.5797 | 0.9704 | 6763 | 6763 |

Selected strategy (validation F1, then recall, then accuracy): **`none`**. Validation and test distributions are untouched: {'0': '1449', '1': '51'} / {'0': '1449', '1': '51'}.

_Generated by `scripts/generate_docs.py` from `results/ann/imbalance_strategy_comparison.csv`, `results/ann/imbalance_strategy.json` on 2026-12-07 17:13 UTC._
<!-- /AUTOGEN:ann_imbalance -->

Source: `results/ann/imbalance_strategy_comparison.csv`,
`results/ann/imbalance_strategy.json`, figure
`results/ann/figures/07_oversampling_before_after.png`.

**Decision.** The same primary criterion as the model grid — **validation F1 for
the failure class**, then recall, then accuracy — is applied here, so the
imbalance decision and the architecture decision cannot contradict each other.
Resampling and class weighting raise failure-class recall at the cost of a
large precision drop; whether that trade is worth it is decided by validation
F1, not by preference. Augmentation is therefore applied only if it wins on
that criterion, and the outcome is recorded as an evidence-based decision
rather than an omission.

Resampling, when active, is applied to the **training split only**. Class
weights are computed from the training labels only. The before/after figure
shows the training distribution before and after resampling, while validation
and test keep their original 3.4 % failure rate — the persisted
`imbalance_strategy.json` records all four distributions explicitly.

---

## 6. ANN architectures

All are dense feed-forward networks with ReLU hidden layers and a single
sigmoid output, compiled with **Adam + binary cross-entropy**, batch size 32,
early stopping on `val_loss` (patience 15, min_delta 1e-4, best weights
restored), maximum 300 epochs, seeds fixed (`tf.keras.utils.set_random_seed` +
`enable_op_determinism`).

| Name | Layers | Parameters (8 inputs) |
|---|---|---:|
| SMALL | Input → Dense(16, ReLU) → Dense(1, Sigmoid) | 161 |
| MEDIUM | Input → Dense(64, ReLU) → Dense(32, ReLU) → Dense(1, Sigmoid) | 2,689 |
| LARGE | Input → Dense(128, ReLU) → Dense(64, ReLU) → Dense(32, ReLU) → Dense(1, Sigmoid) | 11,521 |

`model.summary()` for all three is printed in `notebooks/02_ANN_Training.ipynb`.

---

## 7. ANN development grid (9 runs, validation only)

Source: `results/ann/ann_experiments.csv`,
`results/ann/tables/ann_experiment_summary.csv`,
figure `results/ann/figures/09_params_vs_val_accuracy.png`.

<!-- AUTOGEN:ann_grid -->
| Architecture | LR | Parameters | Train acc. | Val acc. | Val P(1) | Val R(1) | Val F1(1) | Val ROC-AUC | Val loss | Epochs | Train time (s) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SMALL | 0.01 | 161 | 0.9826 | 0.9780 | 0.7368 | 0.5490 | 0.6292 | 0.9693 | 0.0716 | 109 | 53.33 |
| SMALL | 0.001 | 161 | 0.9837 | 0.9760 | 0.6829 | 0.5490 | 0.6087 | 0.9737 | 0.0611 | 250 | 123.41 |
| SMALL | 0.0001 | 161 | 0.9754 | 0.9700 | 0.6250 | 0.2941 | 0.4000 | 0.9250 | 0.0941 | 300 | 120.83 |
| MEDIUM | 0.01 | 2,689 | 0.9843 | 0.9807 | 0.7895 | 0.5882 | 0.6742 | 0.9744 | 0.0656 | 40 | 16.08 |
| MEDIUM | 0.001 | 2,689 | 0.9900 | 0.9773 | 0.6809 | 0.6275 | 0.6531 | 0.9763 | 0.0643 | 119 | 47.28 |
| MEDIUM | 0.0001 | 2,689 | 0.9869 | 0.9800 | 0.7692 | 0.5882 | 0.6667 | 0.9666 | 0.0646 | 300 | 118.64 |
| LARGE | 0.01 | 11,521 | 0.9840 | 0.9787 | 0.9524 | 0.3922 | 0.5556 | 0.9790 | 0.0521 | 51 | 22.25 |
| LARGE | 0.001 | 11,521 | 0.9839 | 0.9747 | 0.6667 | 0.5098 | 0.5778 | 0.9637 | 0.0729 | 27 | 13.55 |
| LARGE | 0.0001 | 11,521 | 0.9909 | 0.9787 | 0.7021 | 0.6471 | 0.6735 | 0.9768 | 0.0613 | 160 | 66.71 |

Phase 1 (development): training and validation metrics only. **No candidate was evaluated on the test split.** Training time is wall-clock and varies with machine load.

_Generated by `scripts/generate_docs.py` from `results/ann/tables/ann_experiment_summary.csv`, `results/ann/ann_experiments.csv` on 2026-12-07 17:13 UTC._
<!-- /AUTOGEN:ann_grid -->

### Observations

* **Validation accuracy is nearly flat** across a 70× span of model capacity
  (161 → 11,521 parameters). The task is close to a capacity ceiling for this
  feature set; extra width buys almost nothing.
* **Learning rate matters more than size** at the extremes: lr = 1e-4 is the
  slowest and is the only setting where SMALL degrades clearly.
* **The smallest network is competitive**, which is the expected
  performance/complexity trade-off result for a 6-feature tabular problem.
* **Test metrics are absent by construction** (see §8). §4.6's requirement to
  compare architectures and learning rates is satisfied on validation data,
  which is the only data a development decision may use.

### 7.1 Why accuracy cannot be the selection criterion

With 3.39 % failures, the constant "no failure" prediction already scores
96.6 % accuracy. A model that detects a minority of failures can therefore
*look* excellent: the accuracy-leading configuration is not necessarily the one
that is useful on a factory floor. Accuracy also treats a missed failure and a
false alarm as equally wrong, which is not true operationally.

* **Recall** (failure class) measures the share of real failures that are
  caught; a missed failure can mean unplanned downtime or a damaged machine.
* **Precision** measures the share of alarms that are real; too many false
  alarms exhaust maintenance crews and erode trust in the system.
* **F1** is the harmonic mean of the two, so it cannot be maximised by
  predicting almost nothing (recall → 0) or by alarming constantly
  (precision → 0).

Maximising recall is *not* automatically optimal: the cost of a false alarm is
not zero. F1 is used as the primary criterion because it forces the model to
balance both errors without inventing a monetary cost ratio; recall is the
tie-breaker because, at equal F1, catching more failures is preferable.

### 7.2 Model-selection protocol

1. **Criterion.** Highest **validation F1** of the failure class, then
   validation recall, then validation accuracy, then lowest validation loss,
   then fewest parameters (configuration: `ann.selection` in `config.yaml`).
2. **Data.** Validation only. The test split is not read during Phase 1.
3. **Academic comparison preserved.** All nine architecture × learning-rate
   combinations are still trained and reported (table above), including the
   accuracy-versus-parameters comparison required by §4.6.
4. **Transparency.** The accuracy-leading configuration is reported next to the
   selected one so the two rules can be compared explicitly.

**Selected configuration (operational model)**

<!-- AUTOGEN:ann_selection -->
| Selection | Architecture | LR | Parameters | Val acc. | Val precision (1) | Val recall (1) | Val F1 (1) |
|:---|---:|---:|---:|---:|---:|---:|---:|
| Operational selection (validation F1) | MEDIUM | 0.01 | 2,689 | 0.9807 | 0.7895 | 0.5882 | 0.6742 |
| Accuracy-leading (comparison only) | MEDIUM | 0.01 | 2,689 | 0.9807 | 0.7895 | 0.5882 | 0.6742 |

Selection basis: `validation val_f1 (desc), then val_recall, then val_accuracy, then best_val_loss, then parameter count (asc); validation only`. Test set used for selection: **no**.

_Generated by `scripts/generate_docs.py` from `results/ann/selected_model.json`, `results/ann/ann_experiments.csv` on 2026-12-07 17:13 UTC._
<!-- /AUTOGEN:ann_selection -->

### 7.3 Decision-threshold selection

A probability is not a decision. The conventional 0.5 cut-off is arbitrary and,
for a 3.39 % positive class trained with cross-entropy, systematically
conservative. The threshold is therefore optimised **on validation predictions
alone**: every candidate in [0.05, 0.95] (step 0.01, 0.5 included) is applied,
and the one maximising validation F1 is kept (ties: recall, accuracy, proximity
to 0.5). The full trace is `results/ann/threshold_optimization.csv`; the
selected value is stored in the model metadata and used for the single final
test evaluation. **Test labels never enter this step.**

<!-- AUTOGEN:ann_threshold -->
| Validation threshold | Precision (1) | Recall (1) | F1 (1) | Accuracy | Predicted failures |
|:---|---:|---:|---:|---:|---:|
| **0.33** (selected) | 0.7391 | 0.6667 | 0.7010 | 0.9807 | 46 |
| 0.50 (conventional, for comparison) | 0.7895 | 0.5882 | 0.6742 | 0.9807 | 38 |

Objective: maximise validation **f1**; ties broken by recall, then accuracy, then proximity to 0.5. Candidates: 91 thresholds in [0.05, 0.95] evaluated on 1500 validation samples (51 failures). Test labels were not used.

_Generated by `scripts/generate_docs.py` from `results/ann/threshold_optimization.csv`, `results/ann/final_evaluation.json` on 2026-12-07 17:13 UTC._
<!-- /AUTOGEN:ann_threshold -->

### 7.4 Two-phase workflow (test-set isolation)

| Phase | Actions | Test set |
|---|---|---|
| 1 — Development | imbalance study, 9 trainings, validation comparison, model selection, threshold selection | **not read** |
| 2 — Final evaluation | retrain selected model, apply frozen threshold, one test evaluation, figures, persistence | read once |

Earlier exploratory runs did score all nine candidates on the test set. Those
records are **not deleted**: they are archived, clearly labelled, under
`results/ann/historical/ann_experiments_exploratory_test_metrics.csv` and were
not used for any corrected decision.

---

## 8. Validation-instance demonstration

Source: `results/ann/validation_prediction.json`.

A real validation row is taken deterministically (first true-failure sample of
the validation split) and scored by the selected model:

| Field | Value |
|---|---|
| Validation index | 22 |
| UDI | 5,062 |
| Type | L |
| Air temperature | 304.0 K |
| Process temperature | 312.9 K |
| Rotational speed | 1,363 rpm |
| Torque | 62.5 Nm |
| Tool wear | 200 min |
| Ground truth | **Failure (1)** |
| Predicted class | **Failure (1)** |
| P(no failure) | 0.0240 |
| P(failure) | **0.9760** |
| Correct | yes |

The model input vector after encoding/scaling is stored alongside
(`model_input_values`), so the transformation from raw sensor values to network
inputs is auditable. The prediction uses the validation-selected threshold
from §7.3, which is recorded in the same JSON (`decision_threshold`).

---

## 9. Final ANN evaluation on the test set

Source: `results/ann/final_test_evaluation.txt`,
`results/ann/final_evaluation.json`,
`results/ann/test_classification_report.json`.

<!-- AUTOGEN:ann_final -->
| Threshold | Accuracy | Precision (1) | Recall (1) | F1 (1) | ROC-AUC | Confusion matrix |
|:---|---:|---:|---:|---:|---:|---:|
| **0.33** (operational) | 0.9760 | 0.7419 | 0.4510 | 0.5610 | 0.9665 | {'tn': 1441, 'fp': 8, 'fn': 28, 'tp': 23} |
| 0.50 (comparability only) | 0.9767 | 0.8333 | 0.3922 | 0.5333 | 0.9665 | {'tn': 1445, 'fp': 4, 'fn': 31, 'tp': 20} |

Model: MEDIUM, lr = 0.01, strategy `none`, 2,689 parameters, 40 epochs. Evaluated on the test set **once**, after model and threshold selection were frozen.

_Generated by `scripts/generate_docs.py` from `results/ann/final_evaluation.json`, `results/ann/final_test_evaluation.txt` on 2026-12-07 17:13 UTC._
<!-- /AUTOGEN:ann_final -->

Figures: `10_confusion_matrix.png` (selected threshold), `11_roc_curve.png`,
`12_probability_distribution.png`, `08_training_curves_best.png`,
`13_experiment_heatmap.png` in `results/ann/figures/`.

The 0.50 row is shown **only for comparability** with the archived exploratory
runs and with the conventional default. The operational model uses the
validation-selected threshold; ROC-AUC is threshold-free and therefore
identical in both rows. Both rows are evaluated on the identical test samples
with the identical model and preprocessing, so the only difference is the
decision rule.

---

## 10. RNN dataset-generation procedure

Implemented verbatim in `src/data/temperature.py`:

```python
np.random.seed(SEED)
N = 6000
t = np.arange(N)
serie = (22
         + 6.0 * np.sin(2 * np.pi * t / 144)
         + 1.5 * np.sin(2 * np.pi * t / (144 * 7))
         + np.random.normal(0, 0.6, N))
```

`SEED = 42` (from `config.yaml`). A test re-derives the series from the literal
formula and asserts exact equality, so the implementation cannot drift from the
subject. Generated properties (read from
`results/rnn/dataset_generation.json`, which is written by the pipeline):
min 13.1686 °C, max 31.0375 °C, mean 22.0348 °C, std 4.4107 °C. The training
split alone has mean 22.0530 °C and std 4.4029 °C; those are the values used
for normalisation (§11), which is why sigma differs slightly from the
whole-series standard deviation.

---

## 11. Chronological split, normalisation and sliding windows

* **Split** (identical to the subject's slicing): train = `serie[:4200]`,
  validation = `serie[4200:5100]`, test = `serie[5100:6000]`.
  **No shuffling anywhere.**
* **Normalisation**: `mu = train.mean()`, `sigma = train.std()` →
  mu = 22.0530, sigma = 4.4029. Validation and test are transformed with these
  training statistics only (never refitted).
* **Windowing** (`fenetrer`, completed as required):

```python
FENETRE = 48
for i in range(len(s) - fenetre):
    X.append(s[i : i + fenetre])
    y.append(s[i + fenetre])
```

  → `X` shape `(samples, 48, 1)`, `y` shape `(samples,)`; 48 measurements = 8 h
  of history, horizon = the next measurement (10 min).

* **Boundaries.** Windows are built **independently inside each split**. No
  window mixes two splits and no target crosses a split boundary; the price is
  that each split yields `len(split) − fenetre` samples (4,152 / 852 / 852 at
  fenêtre 48). This is the safest choice against temporal leakage and is stated
  explicitly because it is a methodological decision, not an accident.

Source: `results/rnn/windowing_metadata.json`.

---

## 12. Naive baseline, MLP, SimpleRNN and LSTM

Settings exactly as prescribed: Adam, MSE, MAE metric, **15 epochs**, batch 64,
validation data supplied to `fit`, seeds fixed before each model.

**Metric scale.** MAE is computed in **normalised** units — the training-set
standard-deviation space the models are trained and evaluated in. It is *not* a
temperature. The Celsius value is obtained by reversing the training-only
normalisation, `MAE(°C) = MAE(normalised) × sigma` with `sigma` = 4.4029 °C
(the same transformation used for the plots), and is reported as a separate
column. Both columns are computed on the same test samples for every model.

<!-- AUTOGEN:rnn_models -->
| Model | Parameters | Test MAE (normalised) | Test MAE (°C) | Test RMSE (normalised) | Validation MAE (normalised) | Train time (s) |
|:---|---:|---:|---:|---:|---:|---:|
| Naive | - | 0.1650 | 0.7264 | 0.2049 | 0.1579 | 0.00 |
| MLP | 3201 | 0.1292 | 0.5689 | 0.1605 | 0.1267 | 3.31 |
| SimpleRNN | 1121 | 0.1261 | 0.5551 | 0.1589 | 0.1224 | 6.74 |
| LSTM | 4385 | 0.1187 | 0.5226 | 0.1499 | 0.1170 | 11.08 |

MAE is reported in **two scales**: *normalised* (training-set standard deviations, the space the models are trained in) and *degrees Celsius* (multiply by sigma = 4.4029). Same test samples for every model (window = 48).

_Generated by `scripts/generate_docs.py` from `results/rnn/model_comparison.csv`, `results/rnn/model_comparison.json` on 2026-12-07 17:13 UTC._
<!-- /AUTOGEN:rnn_models -->

Source: `results/rnn/model_comparison.csv`, `results/rnn/model_comparison.json`.

**Observations.** All three networks beat the naive persistence baseline; the
LSTM achieves the lowest test MAE in both scales, the expected benefit of an
explicit recurrent state. The SimpleRNN reaches almost the LSTM's accuracy with
4× fewer parameters.

Figures: `01_temperature_series.png`, `02_first_week_zoom.png`,
`03_training_curves_{MLP,SimpleRNN,LSTM}.png`,
`04_actual_vs_predicted_*.png`, `06_model_comparison.png`,
`07_error_distributions.png`, `08_comparison_table.png`.
All predicted curves are inverse-transformed to °C.

---

## 13. Window-size experiments (6 / 48 / 144)

Source: `results/rnn/window_experiments.csv`,
`results/rnn/window_experiments.json`, figure `05_window_experiments.png`.

### 13.1 Professor-prescribed evaluation (independent windows)

The prescribed `fenetrer` builds windows inside each split, so a window of size
`w` yields `len(split) − w` samples: 894 / 852 / 756 test predictions for
6 / 48 / 144. This table is the required comparison and is preserved as-is.

<!-- AUTOGEN:rnn_windows -->
| Window | History | Model | Parameters | Test MAE (normalised) | Test MAE (°C) | Test targets | Train time (s) |
|:---|---:|---:|---:|---:|---:|---:|---:|
| 6 | 1 h | Naive | - | 0.1632 | 0.7187 | 894 | 0.00 |
| 6 | 1 h | MLP | 513 | 0.1465 | 0.6450 | 894 | 3.25 |
| 6 | 1 h | LSTM | 4385 | 0.1466 | 0.6454 | 894 | 5.02 |
| 48 | 8 h | Naive | - | 0.1650 | 0.7264 | 852 | 0.00 |
| 48 | 8 h | MLP | 3201 | 0.1292 | 0.5689 | 852 | 3.11 |
| 48 | 8 h | LSTM | 4385 | 0.1187 | 0.5226 | 852 | 10.94 |
| 144 | 24 h | Naive | - | 0.1654 | 0.7281 | 756 | 0.00 |
| 144 | 24 h | MLP | 9345 | 0.1434 | 0.6314 | 756 | 3.18 |
| 144 | 24 h | LSTM | 4385 | 0.1212 | 0.5338 | 756 | 25.31 |

Professor-prescribed evaluation: windows are built independently inside each split, so the number of test targets (900 − window) and the target timestamps differ between window sizes. This table is kept unchanged; the common-target analysis below is the additional fairness comparison.

_Generated by `scripts/generate_docs.py` from `results/rnn/window_experiments.csv`, `results/rnn/window_experiments.json` on 2026-12-07 17:13 UTC._
<!-- /AUTOGEN:rnn_windows -->

### 13.2 Additional fairness analysis (common test targets)

Scoring different window sizes on different target timestamps makes MAE values
not strictly comparable. A second analysis therefore evaluates every window
size on the **same** test targets — those the longest window can reach while
its whole input still lies inside the test split
(`test_start + 144 ≤ t < N`, i.e. 756 shared targets). Split boundaries,
training-only normalisation, training windows and model settings are unchanged;
only the set of scored test targets is made common.

<!-- AUTOGEN:rnn_common -->
| Window | Model | Parameters | Test MAE (normalised) | Test MAE (°C) | Common test targets |
|:---|---:|---:|---:|---:|---:|
| 6 | Naive | - | 0.1654 | 0.7281 | 756 |
| 6 | MLP | 513 | 0.1480 | 0.6515 | 756 |
| 6 | LSTM | 4385 | 0.1476 | 0.6497 | 756 |
| 48 | Naive | - | 0.1654 | 0.7281 | 756 |
| 48 | MLP | 3201 | 0.1302 | 0.5733 | 756 |
| 48 | LSTM | 4385 | 0.1196 | 0.5265 | 756 |
| 144 | Naive | - | 0.1654 | 0.7281 | 756 |
| 144 | MLP | 9345 | 0.1434 | 0.6314 | 756 |
| 144 | LSTM | 4385 | 0.1212 | 0.5338 | 756 |

Additional fairness analysis: every window size is scored on the same 756 target timestamps (indices 5244–5999), so MAE is directly comparable. Split boundaries, training-only normalisation and the training windows are unchanged.

_Generated by `scripts/generate_docs.py` from `results/rnn/common_target_window_experiments.csv`, `results/rnn/common_target_window_experiments.json` on 2026-12-07 17:13 UTC._
<!-- /AUTOGEN:rnn_common -->

This is an **additional** analysis, not a replacement: §13.1 remains the
professor-prescribed experiment. Chronology is never sacrificed for identical
sample counts — the common set is obtained by dropping the earliest test
targets, not by letting windows cross the validation boundary.

### 13.3 Reading the results

* A 1-hour window is clearly too short: it barely improves on the naive
  persistence baseline. One hour does not contain enough phase information
  from the 24-hour cycle.
* The 8-hour window (48) is the strongest setting, and the LSTM gains most
  from it.
* A full 24-hour window (144) does not help further: it triples the MLP's
  input dimension for a worse MAE, and it doubles the LSTM's training time for
  a slightly worse MAE. More history is not automatically better — it dilutes
  the most recent, most informative measurements.
* Section 13.2 confirms the ordering on identical targets, so the conclusion
  about window 48 does not depend on which test samples each window happened
  to reach.

---

## 14. Model persistence and metadata

| Artifact | Path | Content |
|---|---|---|
| Best ANN | `models/ann/best_ann_model.keras` | Selected operational model |
| ANN preprocessing | `models/ann/preprocessor.joblib` | Fitted `ColumnTransformer` |
| ANN inputs | `models/ann/features.json` | Feature order, raw columns, exclusions, target encoding |
| ANN config | `models/ann/training_config.json` | Architecture, features, preprocessing reference, strategy, LR, threshold + rule, selection criterion + accuracy-leader, seed, validation and test metrics |
| ANN threshold trace | `results/ann/threshold_optimization.{csv,json}` | Every candidate threshold and its validation metrics |
| MLP / SimpleRNN / LSTM | `models/rnn/{mlp,simplernn,lstm}_w48.keras` | Window 48 models |
| Window models | `models/rnn/*_w6.keras`, `*_w144.keras` | Prescribed window experiments |
| Common-target models | `models/rnn/*_commontarget.keras` | Additional fairness analysis |
| RNN config | `models/rnn/rnn_config.json` | Architecture per model, window, mean/std (training only), training settings, seed, MAE in normalised and Celsius units |

No model is saved without the preprocessing information required to use it:
`training_config.json` references `preprocessor.joblib`, lists the exact input
feature order, and records the threshold that must be applied to the sigmoid
output. `scripts/verify_artifacts.py` reloads every artifact and re-derives its
metrics, and checks that the metadata keys above are present.

Reload is verified by tests (`test_model_serialization_roundtrip`,
`test_rnn_serialization_roundtrip`, `test_persisted_pipeline_model_is_loadable`)
which assert that a reloaded model reproduces the original predictions to 1e-6.

---

## 15. Automated tests

`pytest tests -q` → see `results/TEST_RESULTS.txt` for the exact run (the suite
grew with the correction work: selection, threshold, common-target and
result-consistency tests were added).

Coverage by requirement:

| Area | Tests |
|---|---|
| Data | dimensions (10,000 × 14), exact target composition (339 failures), feature selection disjoint from identifiers/leakage labels, target separated from inputs, split sizes 7000/1500/1500, disjoint UDI sets, class rate preserved in all three splits |
| Preprocessing | cleaning no-op + imputation + duplicate removal, one-hot columns, unseen category, scaler fitted on train (stored means vs dataset means), train standardisation, val/test transformed with train parameters, oversampling balances only training, class weights formula |
| ANN | three distinct architectures, sigmoid output, `(n,1)` output shape, probabilities in [0,1], decision rule, metric consistency, learning, serialization round-trip, Adam + BCE, persisted artifact loadable |
| RNN | exact length 6000, reproducibility, exact match to the professor's formula, plausible statistics, chronological split 4200/900/900, time order preserved, train-only normalisation, zero-mean unit-std training, window shapes for 6/48/144, `fenetrer` correctness, one-step horizon, short-series error, naive baseline formula, model output shape, MLP param formula, recurrent layer presence, linear output, compile config, serialization round-trip, prescribed training settings |
| ANN selection policy | validation-F1 selection beats an accuracy-leading / low-recall model; recall then parameter-count tie-breaks; accuracy-leader reported; development experiment exposes no test metric; oversampling/class weights use training labels only; saved feature order matches the preprocessor; persisted metadata complete and `test_set_used = false` |
| ANN threshold policy | candidate grid contains 0.5 and is monotone; optimisation maximises validation F1 on a hand-checkable case; deterministic function of validation data only |
| RNN common targets | common start keeps every window inside the test split; window-independent sample count; identical targets for every window; only past observations in inputs; train/validation untouched; chronology preserved; inverse normalisation returns Celsius |
| Results consistency | summary table equals the source experiments; selection metadata equals the final evaluation; RNN tables carry normalised and Celsius scales; documentation tables reproduce the CSV values; provenance manifest exists |

---

## 16. Limitations and technical observations

1. **Extreme class imbalance (3.39 %).** The failure class is rare, so a single
   operating point is always a compromise between missed failures and false
   alarms. The threshold is now chosen on validation F1 (§7.3) instead of being
   fixed at 0.5, but a specific false-alarm/failure cost ratio was not
   available; a cost-sensitive threshold remains future work.
2. **Feature ceiling.** Validation accuracy is essentially flat across 161 →
   11,521 parameters, indicating the six physical variables limit the
   achievable performance more than model capacity does.
3. **Two-phase test isolation.** Phase 1 (development) never reads the test
   split; Phase 2 evaluates the selected model and frozen threshold once. The
   earlier exploratory run that scored all nine candidates on test is archived
   under `results/ann/historical/` and did not influence the corrected
   selection.
4. **Single seed per configuration.** Runs are fully seeded and reproducible:
   two independent executions of the 9-experiment grid produced identical
   metrics (only wall-clock times differ). Variance *across different seeds*
   is however not quantified — multi-seed averaging would be the next
   methodological step.
5. **Windowing boundary policy** discards the last `fenetre` points of each
   split instead of carrying windows across boundaries; this trades ~1 % of
   samples for a strict no-leakage guarantee.
6. **Naive baseline is strong on this generator.** Because the noise is 0.6 °C
   against a 24-hour sinusoid, persistence already gives a low error; the
   relative gains of the networks are therefore more meaningful than their
   absolute MAE.
7. **Hardware.** Training ran on CPU (TensorFlow 2.22, Python 3.14, Windows).
   Total runtime is a few minutes for the whole ANN grid and under a minute for
   the RNN comparison, so no experimental setting had to be reduced.
8. **No calibration analysis.** Probabilities are used through a threshold;
   reliability curves, Brier score and per-failure-mode breakdown are not
   computed. The recorded ROC-AUC is threshold-free but does not measure
   probability calibration.

---

## 17. Provenance of the reported numbers

Every table in this document that contains experiment values is generated by
`scripts/generate_docs.py` from the persisted CSV/JSON artifacts (the
`AUTOGEN` markers in the source Markdown). Nothing is typed by hand, so a table
cannot drift away from its source file. The same script writes
`results/experiment_manifest.json`, which records the seed, the full
configuration, the software versions, the paths of every source artifact, and
which files are historical.

<!-- AUTOGEN:provenance -->
| Item | Value |
|:---|---:|
| Python | 3.14.3 |
| TensorFlow | 2.22.0 |
| Keras | 3.16.0 |
| scikit-learn | 1.9.1 |
| pandas | 3.1.2 |
| NumPy | 2.5.5 |
| Seed | 42 |
| Generated at | 2026-12-07 17:13 UTC |
| Platform | Windows-11-10.0.26300-SP0 |
<!-- /AUTOGEN:provenance -->

Run order for a full reproduction:

```bash
python scripts/run_ann_pipeline.py     # Phase 1 + Phase 2 (ANN)
python scripts/run_rnn_pipeline.py     # models, windows, common targets
python scripts/generate_docs.py        # tables + manifest from artifacts
python -m pytest tests -q              # automated checks
python scripts/verify_artifacts.py     # reload and re-derive every metric
```
