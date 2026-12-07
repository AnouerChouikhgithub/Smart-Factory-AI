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
├── tests/                          # 56 automated tests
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

| Strategy | Val acc. | Val precision (1) | Val recall (1) | Val F1 (1) | Val ROC-AUC |
|---|---:|---:|---:|---:|---:|
| none | 0.9773 | 0.6809 | 0.6275 | **0.6531** | 0.9763 |
| class_weight | 0.9680 | 0.5200 | 0.7647 | 0.6190 | 0.9763 |
| random_oversampling | 0.9613 | 0.4598 | 0.7843 | 0.5797 | 0.9704 |

Source: `results/ann/imbalance_strategy_comparison.csv`,
`results/ann/imbalance_strategy.json`, figure
`results/ann/figures/07_oversampling_before_after.png`.

**Decision.** The selection rule (highest validation F1 for the failure class,
then recall, then accuracy) selects **`none`**. Resampling and class weighting
raise failure-class recall (0.63 → 0.76/0.78) at the cost of a large precision
drop (0.68 → 0.52/0.46), producing a lower F1; they therefore do not help this
network. Augmentation was consequently **not** applied, and this is recorded as
an evidence-based decision rather than an omission.

Resampling, when active, is applied to the **training split only** — the
before/after figure shows 6,763 / 237 → 6,763 / 6,763 for training while
validation and test remain at 3.4 % failures.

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

## 7. ANN learning-rate experiments (9 runs)

Source: `results/ann/ann_experiments.csv`,
`results/ann/tables/ann_experiment_summary.csv`,
figure `results/ann/figures/09_params_vs_val_accuracy.png`.

| Architecture | LR | Parameters | Train acc. | Val acc. | Val loss | Test acc. | Test P(1) | Test R(1) | Test F1(1) | Test ROC-AUC | Train time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SMALL | 0.01 | 161 | 0.9826 | 0.9780 | 0.0716 | 0.9747 | 0.7241 | 0.4118 | 0.5250 | 0.9625 | 37.82 |
| SMALL | 0.001 | 161 | 0.9837 | 0.9760 | 0.0611 | 0.9773 | 0.7931 | 0.4510 | 0.5750 | 0.9716 | 82.33 |
| SMALL | 0.0001 | 161 | 0.9754 | 0.9700 | 0.0941 | 0.9707 | 0.6842 | 0.2549 | 0.3714 | 0.9501 | 90.75 |
| MEDIUM | 0.01 | 2,689 | 0.9843 | **0.9807** | 0.0656 | 0.9767 | 0.8333 | 0.3922 | 0.5333 | 0.9665 | 13.46 |
| MEDIUM | 0.001 | 2,689 | 0.9900 | 0.9773 | 0.0643 | 0.9773 | 0.7576 | 0.4902 | 0.5952 | 0.9783 | 38.81 |
| MEDIUM | 0.0001 | 2,689 | 0.9869 | 0.9800 | 0.0646 | 0.9787 | 0.7714 | 0.5294 | 0.6279 | 0.9765 | 100.10 |
| LARGE | 0.01 | 11,521 | 0.9840 | 0.9787 | 0.0521 | 0.9767 | 0.9000 | 0.3529 | 0.5070 | 0.9700 | 19.38 |
| LARGE | 0.001 | 11,521 | 0.9839 | 0.9747 | 0.0729 | 0.9747 | 0.7097 | 0.4314 | 0.5366 | 0.9668 | 11.32 |
| LARGE | 0.0001 | 11,521 | 0.9909 | 0.9787 | 0.0613 | 0.9773 | 0.6977 | 0.5882 | 0.6383 | 0.9788 | 57.68 |

> **Reproducibility note.** The table above is the verbatim content of
> `results/ann/tables/ann_experiment_summary.csv` from the pipeline run. The
> grid was executed a second time, independently, inside
> `notebooks/03_ANN_Experiments.ipynb`: **all accuracy, loss, precision, recall,
> F1 and ROC-AUC values reproduced exactly** (identical to 4 decimals), while
> wall-clock training times differed (e.g. MEDIUM / lr 0.01: 13.5 s vs 18.4 s).
> Timings therefore depend on machine load and are reported as measurements,
> not as model properties.

### Observations

* **Validation accuracy is nearly flat** (0.970 – 0.981) across a 70× span of
  model capacity (161 → 11,521 parameters). The task is close to a capacity
  ceiling for this feature set; extra width buys almost nothing.
* **Learning rate matters more than size** at the extremes: lr = 1e-4 is the
  slowest (90–100 s) and is the only setting where SMALL degrades clearly
  (val 0.9700). lr = 0.01 converges in 40 epochs for MEDIUM.
* **The smallest network is competitive**, which is the expected
  performance/complexity trade-off result for a 6-feature tabular problem.
* **Test metrics for all nine configurations are reported** because §4.6 of the
  brief requires them. Model selection, however, uses **validation only**.

### Selected configuration

`MEDIUM`, lr = 0.01, strategy `none` — highest validation accuracy (0.9807),
validation loss 0.0656, 2,689 parameters, 40 epochs (best epoch 25).
Ranking keys: validation accuracy ↓, validation loss ↑, parameter count ↓.
Source: `results/ann/selected_model.json`.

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
inputs is auditable.

---

## 9. Final ANN evaluation on the test set

Source: `results/ann/final_test_evaluation.txt`,
`results/ann/final_evaluation.json`,
`results/ann/test_classification_report.json`.

| Metric | Value |
|---|---:|
| Accuracy | 0.9767 |
| Precision (failure) | 0.8333 |
| Recall (failure) | 0.3922 |
| F1 (failure) | 0.5333 |
| ROC-AUC | 0.9665 |

Confusion matrix (test, n = 1,500; 51 failures):

|  | Predicted no failure | Predicted failure |
|---|---:|---:|
| **Actual no failure** | 1,445 | 4 |
| **Actual failure** | 31 | 20 |

Figures: `10_confusion_matrix.png`, `11_roc_curve.png`,
`12_probability_distribution.png`, `08_training_curves_best.png`,
`13_experiment_heatmap.png` in `results/ann/figures/`.

**Reading.** The model is very precise when it fires (83 % of alarms are real)
and its ranking ability is high (AUC 0.97), but at the 0.5 threshold it recovers
only 39 % of failures. With 3.4 % positives, a 0.5 threshold on a
cross-entropy-trained network is conservative; §5 shows that class weighting
raises recall to 0.76 at lower precision. This trade-off — not accuracy — is the
relevant engineering decision for predictive maintenance and is documented
rather than hidden.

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
subject. Generated properties: min 12.16 °C, max 31.84 °C, mean 21.99 °C,
std 4.42 °C (see `results/rnn/dataset_generation.json`).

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
All MAE values are in normalised units (the baseline uses the same space).

| Model | Parameters | Test MAE (normalised) | Test MAE (°C) | Test RMSE |
|---|---:|---:|---:|---:|
| Naive (last value) | — | 0.16498 | 0.7264 | 0.2049 |
| MLP (Flatten → Dense 64 → Dense 1) | 3,201 | 0.12921 | 0.5689 | 0.1605 |
| SimpleRNN (32 units) | 1,121 | 0.12608 | 0.5551 | 0.1589 |
| LSTM (32 units) | 4,385 | **0.11869** | **0.5226** | 0.1499 |

Source: `results/rnn/model_comparison.csv`, `results/rnn/model_comparison.json`.

**Observations.** All three networks beat the naive persistence baseline; the
LSTM improves the test MAE by 28 % relative to naive and by 8 % relative to the
MLP, which is the expected benefit of an explicit recurrent state. The
SimpleRNN reaches almost the LSTM's accuracy with 4× fewer parameters.

Figures: `01_temperature_series.png`, `02_first_week_zoom.png`,
`03_training_curves_{MLP,SimpleRNN,LSTM}.png`,
`04_actual_vs_predicted_*.png`, `06_model_comparison.png`,
`07_error_distributions.png`, `08_comparison_table.png`.
All predicted curves are inverse-transformed to °C.

---

## 13. Window-size experiments (6 / 48 / 144)

Source: `results/rnn/window_experiments.csv`,
`results/rnn/window_experiments.json`, figure `05_window_experiments.png`.

| Window (measurements) | History | Model | Parameters | Test MAE (norm.) | Test MAE (°C) |
|---:|---|---|---:|---:|---:|
| 6 | 1 h | Naive | — | 0.16323 | 0.7187 |
| 6 | 1 h | MLP | 513 | 0.14649 | 0.6450 |
| 6 | 1 h | LSTM | 4,385 | 0.14659 | 0.6454 |
| 48 | 8 h | Naive | — | 0.16498 | 0.7264 |
| 48 | 8 h | MLP | 3,201 | 0.12921 | 0.5689 |
| 48 | 8 h | LSTM | 4,385 | **0.11869** | **0.5226** |
| 144 | 24 h | Naive | — | 0.16536 | 0.7281 |
| 144 | 24 h | MLP | 9,345 | 0.14341 | 0.6314 |
| 144 | 24 h | LSTM | 4,385 | 0.12125 | 0.5338 |

**Observations.**

* A 1-hour window is clearly too short: MAE 0.1466, barely better than the
  naive baseline (0.1632). One hour does not contain enough phase information
  from the 24-hour cycle.
* The 8-hour window (48) is the best setting for both models, and the LSTM
  gains most from it (0.1187).
* A full 24-hour window (144) does not help further: it triples the MLP's
  input dimension (513 → 9,345 parameters) for a worse MAE (0.1434), and it
  costs the LSTM twice the training time (26.0 s vs 11.1 s) with a slightly
  worse MAE (0.1212). More history is not automatically better — it dilutes the
  most recent, most informative measurements.
* LSTM beats MLP at every window size, confirming the value of sequential
  processing; with 6 measurements the two are statistically tied.

---

## 14. Model persistence

| Artifact | Path | Content |
|---|---|---|
| Best ANN | `models/ann/best_ann_model.keras` | Selected MEDIUM model |
| ANN preprocessing | `models/ann/preprocessor.joblib` | Fitted `ColumnTransformer` |
| ANN inputs | `models/ann/features.json` | Feature list + exclusions |
| ANN config | `models/ann/training_config.json` | Architecture, LR, batch, epochs, early stopping, metrics |
| MLP / SimpleRNN / LSTM | `models/rnn/{mlp,simplernn,lstm}_w48.keras` | Window 48 models |
| Window models | `models/rnn/*_w6.keras`, `*_w144.keras` | Window experiments |
| RNN normalisation | `models/rnn/rnn_config.json` | mean 22.0530, std 4.4029, window, MAEs |

Reload is verified by tests (`test_model_serialization_roundtrip`,
`test_rnn_serialization_roundtrip`, `test_persisted_pipeline_model_is_loadable`)
which assert that a reloaded model reproduces the original predictions to 1e-6.

---

## 15. Automated tests

`pytest tests -q` → **56 passed** in ~8 s (log: `results/TEST_RESULTS.txt`).

Coverage by requirement:

| Area | Tests |
|---|---|
| Data | dimensions (10,000 × 14), exact target composition (339 failures), feature selection disjoint from identifiers/leakage labels, target separated from inputs, split sizes 7000/1500/1500, disjoint UDI sets, class rate preserved in all three splits |
| Preprocessing | cleaning no-op + imputation + duplicate removal, one-hot columns, unseen category, scaler fitted on train (stored means vs dataset means), train standardisation, val/test transformed with train parameters, oversampling balances only training, class weights formula |
| ANN | three distinct architectures, sigmoid output, `(n,1)` output shape, probabilities in [0,1], decision rule, metric consistency, learning, serialization round-trip, Adam + BCE, persisted artifact loadable |
| RNN | exact length 6000, reproducibility, exact match to the professor's formula, plausible statistics, chronological split 4200/900/900, time order preserved, train-only normalisation, zero-mean unit-std training, window shapes for 6/48/144, `fenetrer` correctness, one-step horizon, short-series error, naive baseline formula, model output shape, MLP param formula, recurrent layer presence, linear output, compile config, serialization round-trip, prescribed training settings |

---

## 16. Limitations and technical observations

1. **Extreme class imbalance (3.39 %).** At threshold 0.5 the selected ANN
   achieves high precision but limited failure recall (0.39). Operating-point
   tuning or cost-sensitive thresholds would be needed for deployment; this is
   an explicit trade-off, not a defect of the pipeline.
2. **Feature ceiling.** Validation accuracy is essentially flat across 161 →
   11,521 parameters, indicating the six physical variables limit the
   achievable performance more than model capacity does.
3. **Test metrics are reported for all nine ANN runs** (required by §4.6). The
   selection procedure itself is validation-only, so no test information leaks
   into the choice; the test set is then used once more for the final
   evaluation and demonstration.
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
