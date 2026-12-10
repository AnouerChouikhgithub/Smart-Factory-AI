# Smart Factory AI — Technical Documentation

## ANN predictive maintenance and RNN temperature forecasting

> Two independent experiments share one discipline: decisions use validation
> data, the test split is scored once, and every table below is generated from
> the persisted artifacts. Nothing here is estimated or typed by hand.

**Contents**

1. [Overview and layout](#1-overview-and-layout)
2. [Datasets](#2-datasets)
3. [Feature selection and leakage](#3-feature-selection-and-leakage)
4. [Preprocessing](#4-preprocessing)
5. [Why each methodological choice was made](#5-why-each-methodological-choice-was-made)
6. [Class-imbalance study](#6-class-imbalance-study)
7. [ANN architectures](#7-ann-architectures)
8. [ANN development grid and selection](#8-ann-development-grid-and-selection)
9. [Decision threshold and demonstration](#9-decision-threshold-and-demonstration)
10. [Final ANN evaluation](#10-final-ann-evaluation)
11. [RNN data](#11-rnn-data)
12. [RNN models and results](#12-rnn-models-and-results)
13. [Window-size experiments](#13-window-size-experiments)
14. [Artifacts and persistence](#14-artifacts-and-persistence)
15. [Automated tests](#15-automated-tests)
16. [Reproduction](#16-reproduction)
17. [Methodological corrections applied](#17-methodological-corrections-applied)
18. [Limitations](#18-limitations)
19. [Module, script and notebook reference](#19-module-script-and-notebook-reference)
20. [Provenance](#20-provenance)

---

## 1. Overview and layout

```
Smart-Factory-AI/
├── config.yaml                  # seeds, splits, architectures, learning rates, windows
├── Projet_IA_Sujet (2).pdf      # assignment specification
├── data/
│   ├── raw/ai4i2020.csv         # unmodified UCI dataset (10,000 x 14)
│   ├── processed/ann_splits/    # exact train / val / test membership
│   └── generated/temperature_series.csv
├── notebooks/                    # 01-06, executed with outputs
├── src/
│   ├── config.py                # paths, YAML config, seeding, JSON IO
│   ├── data/                    # load_ann_data.py, temperature.py
│   ├── preprocessing/           # ann_preprocessing.py, rnn_preprocessing.py
│   ├── ann/                     # models, train, experiments, threshold, evaluate
│   ├── rnn/                     # models, train, experiments
│   └── evaluation/              # metrics.py, plots.py
├── scripts/                     # pipeline entry points, doc generator, verifier
├── models/{ann,rnn}/            # .keras models + JSON/joblib metadata
├── results/{ann,rnn}/           # CSV / JSON tables and figures
├── tests/                       # 7 modules, 80 automated tests
├── presentation/                # final deck, script, chart assets, narration audio
└── docs/                        # this reference, compliance matrix, limitations
```

There is no `requirements.txt` in the current tree: it was removed during the
last repository cleanup. The dependency set is listed in §16 and the versions in
use are recorded in `results/experiment_manifest.json`.

The presentation keeps its final deliverables (PPTX, speaker script, six chart
PNGs, three photographs, full narration, 13 per-slide MP3s, narration manifest).
The build scripts, the design blueprint and the PDF export were removed in the
same cleanup, so the deck is no longer regenerable from this repository; export
a PDF from the PPTX if one is needed.

**One implementation.** Notebooks contain no training logic: they import `src/`
modules and display results. A number in a notebook is produced by the same code
as the command-line pipeline.

**One configuration.** `config.yaml` holds the seed, split ratios, selected
features, architectures, learning rates, early-stopping settings, threshold
search range, generator parameters and window sizes. Code reads it; no
hyperparameter is hardcoded twice.

---

## 2. Datasets

### 2.1 ANN — AI4I 2020 Predictive Maintenance

| Property | Value |
|---|---|
| Source | UCI Machine Learning Repository, dataset ID 601 |
| Page | <https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset> |
| Local path | `data/raw/ai4i2020.csv`, unmodified |
| Acquisition | `src/data/load_ann_data.py::download_dataset` (first use, or `force=True`) |
| Samples × columns | 10,000 × 14 |
| Predictive inputs | 6 raw → 8 network inputs after one-hot encoding `Type` |
| Target | `Machine failure` (0/1) |
| Failures | 339 (3.39 %); no failure 9,661 (96.61 %) |
| Missing values / duplicates | 0 / 0 |

Citation: Matzka, S. (2020). *AI4I 2020 Predictive Maintenance Dataset* [Data
set]. UCI Machine Learning Repository. <https://doi.org/10.24432/C5HS5C>

Schema:

| Column | Type | Role |
|---|---|---|
| `UDI` | integer | row identifier — excluded |
| `Product ID` | string | serial identifier — excluded |
| `Type` | string (`L`, `M`, `H`) | product variant — input (one-hot) |
| `Air temperature [K]` | float | input |
| `Process temperature [K]` | float | input |
| `Rotational speed [rpm]` | integer | input |
| `Torque [Nm]` | float | input |
| `Tool wear [min]` | integer | input |
| `Machine failure` | 0/1 | target |
| `TWF`, `HDF`, `PWF`, `OSF`, `RNF` | 0/1 | failure-mode labels — excluded (leakage) |

Cleaning is a verified no-op on this dataset (0 missing, 0 duplicates); the code
still implements median imputation for numeric columns, mode imputation for
`Type` and duplicate removal, so it is correct on dirtier input. Counts are in
`results/ann/cleaning_report.json`.

Stratified split, seed 42, two stages (70/30 then 50/50 of the remainder):

| Split | Rows | Failures | Failure rate |
|---|---:|---:|---:|
| Train | 7,000 | 237 | 3.39 % |
| Validation | 1,500 | 51 | 3.40 % |
| Test | 1,500 | 51 | 3.40 % |

Membership is persisted in `data/processed/ann_splits/{train,val,test}.csv`
(UDI, target and the six inputs), so the exact rows behind every metric can be
recovered.

### 2.2 RNN — synthetic IoT temperature series

The series is generated, not measured. Because the ground-truth generator is
known exactly, the experiment isolates the modelling question (does recurrence
help?) from data-acquisition noise.

```python
np.random.seed(SEED)
N = 6000
t = np.arange(N)
serie = (22
         + 6.0 * np.sin(2 * np.pi * t / 144)
         + 1.5 * np.sin(2 * np.pi * t / (144 * 7))
         + np.random.normal(0, 0.6, N))
```

| Parameter | Value |
|---|---|
| Seed / samples | 42 / 6,000 |
| Sampling interval | 10 minutes (144 per day) |
| Base temperature | 22.0 °C |
| Daily amplitude / period | 6.0 °C / 144 samples |
| Weekly amplitude / period | 1.5 °C / 1,008 samples |
| Noise standard deviation | 0.6 °C |

Saved to `data/generated/temperature_series.csv` (`index`,
`timestamp_minutes`, `temperature`).

Whole-series statistics from `results/rnn/dataset_generation.json`: min
13.1686 °C, max 31.0375 °C, mean 22.0348 °C, std 4.4107 °C. The training split
alone has **mean 22.0530 °C and std 4.4029 °C**; those are the normalisation
constants, which is why sigma differs slightly from the whole-series value.

A test re-derives the series from the literal formula and asserts exact
equality, so the implementation cannot drift from the assignment.

---

## 3. Feature selection and leakage

Selected inputs: `Type` (categorical) and the five physical variables.

| Column | Reason for exclusion |
|---|---|
| `UDI` | row identifier, no physical meaning |
| `Product ID` | serial identifier, high cardinality, no physical meaning |
| `TWF`, `HDF`, `PWF`, `OSF`, `RNF` | failure-mode labels: they encode *whether and why* a failure occurred → target leakage |
| `Machine failure` | the target itself |

At inference time nobody knows the failure mode before the failure, so keeping
those columns would produce an excellent score and a useless model. The
exclusion is enforced twice: in `config.yaml` (`ann.excluded_columns`) and by a
check in `select_features` that raises if a configured feature is also excluded.

---

## 4. Preprocessing

1. **Cleaning** — exact duplicates dropped (ignoring `UDI`), missing values
   imputed (numeric median, categorical mode). Verified no-op here.
2. **Split** — two-stage stratified 70/15/15, seed 42; membership persisted.
3. **Encoding and scaling** — one-hot for `Type`, `StandardScaler` for the five
   physical variables, combined in a `ColumnTransformer` **fitted on the
   training split only**. Validation and test are only transformed.
4. **Persistence** — the fitted transformer is saved with the model
   (`models/ann/preprocessor.joblib`) so inference applies the same
   transformation.

Fitting on the full dataset would leak validation/test means, standard
deviations and category frequencies into training. A test asserts that the
stored scaler means equal the training means, not the dataset means.

---

## 5. Why each methodological choice was made

| Decision | Reason |
|---|---|
| AI4I 2020 | real, public, citable benchmark with the industrial scenario and the rare-failure imbalance the project studies |
| Exclude identifiers and failure modes | identifiers let a model memorise rows; failure-mode labels are the target in disguise |
| Stratified split | with 339 failures, an unstratified split can leave too few positives in validation or test, making rare-class metrics noisy |
| Fit preprocessing on train only | otherwise validation/test statistics leak into training |
| Compare three imbalance strategies | the assignment asks for a justified augmentation decision; a measured comparison is evidence, an assumption is not |
| Select on validation F1 | at 3.39 % positives the "always no failure" model scores 96.6 % accuracy, so accuracy rewards missed failures; F1 bounds both error types without inventing a monetary cost |
| Report the accuracy-leading model too | makes the two rules comparable and the choice auditable |
| Tune the threshold on validation | a sigmoid output is a probability, not a decision; 0.5 assumes balanced priors and equal error costs, and neither holds |
| Two phases, test read once | any test-based decision during development makes the final number optimistic |
| Reproduce the generator verbatim | any change to seed, amplitude or filtering would invalidate the comparison with the expected result |
| Chronological split | shuffling would put future observations in training and past ones in test |
| Build windows inside each split | prevents training windows from containing validation points and test targets from using validation history |
| Keep the naive baseline | a forecast metric is meaningless without a reference; persistence is free and strong on this generator |
| Report MAE in two units | normalised MAE is not a temperature; calling 0.1187 "0.1187 °C" would understate the error by a factor of 4.4 |
| Add the common-target analysis | the prescribed windows score different target timestamps, so their MAE values are not strictly comparable |
| Vary only MLP and LSTM by window | that is what the assignment asks for; adding SimpleRNN everywhere would create results nobody requested |

---

## 6. Class-imbalance study

Three strategies, identical settings (MEDIUM architecture, lr 0.001, same
seeds), scored on the **validation** split. The positive rate is 3.39 %, so the
constant "no failure" prediction already reaches 96.6 % accuracy.

<!-- AUTOGEN:ann_imbalance -->
| Strategy | Val acc. | Val precision (1) | Val recall (1) | Val F1 (1) | Val ROC-AUC | Train class 0 | Train class 1 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| none | 0.9773 | 0.6809 | 0.6275 | **0.6531** | 0.9763 | 6763 | 237 |
| class_weight | 0.9680 | 0.5200 | 0.7647 | 0.6190 | 0.9763 | 6763 | 237 |
| random_oversampling | 0.9613 | 0.4598 | 0.7843 | 0.5797 | 0.9704 | 6763 | 6763 |

Selected strategy (validation F1, then recall, then accuracy): **`none`**. Validation and test distributions are untouched: {'0': '1449', '1': '51'} / {'0': '1449', '1': '51'}.

_Generated by `scripts/generate_docs.py` from `results/ann/imbalance_strategy_comparison.csv`, `results/ann/imbalance_strategy.json` on 2026-12-10 13:02 UTC._
<!-- /AUTOGEN:ann_imbalance -->

**Decision.** The same primary criterion as the model grid is applied here
(validation F1, then recall, then accuracy), so the imbalance decision and the
architecture decision cannot contradict each other. `none` wins, so
augmentation is **not applied** — a measured decision, not an omission. The
before/after distributions are still recorded and plotted
(`results/ann/figures/07_oversampling_before_after.png`), because the comparison
itself is the required evidence. Resampling, when active, touches the training
split only; class weights are computed from training labels only. Validation and
test keep their 1,449 / 51 distribution.

---

## 7. ANN architectures

Dense feed-forward networks, ReLU hidden layers, one sigmoid output, Adam +
binary cross-entropy, batch 32, early stopping on `val_loss` (patience 15,
`min_delta` 1e-4, best weights restored), at most 300 epochs. Seeds are fixed
before every build (`tf.keras.utils.set_random_seed` and
`enable_op_determinism`).

| Name | Layers | Parameters (8 inputs) |
|---|---|---:|
| SMALL | Input → Dense(16, ReLU) → Dense(1, Sigmoid) | 161 |
| MEDIUM | Input → Dense(64, ReLU) → Dense(32, ReLU) → Dense(1, Sigmoid) | 2,689 |
| LARGE | Input → Dense(128, ReLU) → Dense(64, ReLU) → Dense(32, ReLU) → Dense(1, Sigmoid) | 11,521 |

`model.summary()` for all three is printed in `notebooks/02_ANN_Training.ipynb`
§4. Definitions: `src/ann/models.py` (`ARCHITECTURES`, `build_and_compile`).

---

## 8. ANN development grid and selection

Nine runs: three architectures × learning rates {0.01, 0.001, 0.0001}, strategy
fixed by the imbalance study (`none`). Phase 1 computes training and validation
metrics only; `results/ann/ann_experiments.csv` has **no `test_*` column**.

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

_Generated by `scripts/generate_docs.py` from `results/ann/tables/ann_experiment_summary.csv`, `results/ann/ann_experiments.csv` on 2026-12-10 13:02 UTC._
<!-- /AUTOGEN:ann_grid -->

**Observations.**

- Validation accuracy is nearly flat (0.9700–0.9807) across a 70× capacity range
  (161 → 11,521 parameters): capacity is not the bottleneck.
- Validation F1 does discriminate (0.4000–0.6742), so configurations that look
  identical by accuracy are not identical.
- lr = 1e-4 is the slowest and the only setting where SMALL degrades clearly.
- The accuracy-leading model is reported next to the selected one. On this grid
  both rules pick the same configuration; that is a finding, not an argument to
  keep accuracy.

**Selection protocol** (`config.yaml → ann.selection`): validation F1 of the
failure class (desc), then validation recall, then validation accuracy, then
lowest validation loss, then fewest parameters. Validation only.

<!-- AUTOGEN:ann_selection -->
| Selection | Architecture | LR | Parameters | Val acc. | Val precision (1) | Val recall (1) | Val F1 (1) |
|:---|---:|---:|---:|---:|---:|---:|---:|
| Operational selection (validation F1) | MEDIUM | 0.01 | 2,689 | 0.9807 | 0.7895 | 0.5882 | 0.6742 |
| Accuracy-leading (comparison only) | MEDIUM | 0.01 | 2,689 | 0.9807 | 0.7895 | 0.5882 | 0.6742 |

Selection basis: `validation val_f1 (desc), then val_recall, then val_accuracy, then best_val_loss, then parameter count (asc); validation only`. Test set used for selection: **no**.

_Generated by `scripts/generate_docs.py` from `results/ann/selected_model.json`, `results/ann/ann_experiments.csv` on 2026-12-10 13:02 UTC._
<!-- /AUTOGEN:ann_selection -->

---

## 9. Decision threshold and demonstration

91 candidate thresholds in [0.05, 0.95] (step 0.01, 0.5 included) are applied
to the selected model's **validation** probabilities; the winner maximises
validation F1 (ties: recall, accuracy, proximity to 0.5). Test labels never
enter this step. The trace is `results/ann/threshold_optimization.{csv,json}`;
the selected value is stored in `models/ann/training_config.json` and
`results/ann/final_evaluation.json` and reused by inference, the demonstration,
the figures and `scripts/verify_artifacts.py`.

<!-- AUTOGEN:ann_threshold -->
| Validation threshold | Precision (1) | Recall (1) | F1 (1) | Accuracy | Predicted failures |
|:---|---:|---:|---:|---:|---:|
| **0.33** (selected) | 0.7391 | 0.6667 | 0.7010 | 0.9807 | 46 |
| 0.50 (conventional, for comparison) | 0.7895 | 0.5882 | 0.6742 | 0.9807 | 38 |

Objective: maximise validation **f1**; ties broken by recall, then accuracy, then proximity to 0.5. Candidates: 91 thresholds in [0.05, 0.95] evaluated on 1500 validation samples (51 failures). Test labels were not used.

_Generated by `scripts/generate_docs.py` from `results/ann/threshold_optimization.csv`, `results/ann/final_evaluation.json` on 2026-12-10 13:02 UTC._
<!-- /AUTOGEN:ann_threshold -->

**Validation-instance demonstration** (`results/ann/validation_prediction.json`).
A real validation row is taken deterministically (first true-failure sample) and
scored by the selected model:

| Field | Value |
|---|---|
| Validation index / UDI | 22 / 5,062 |
| Type | L |
| Air / process temperature | 304.0 K / 312.9 K |
| Rotational speed / torque / tool wear | 1,363 rpm / 62.5 Nm / 200 min |
| Ground truth | Failure (1) |
| Predicted | Failure (1), P(failure) = 0.9760, threshold 0.33 |
| Correct | yes |

The encoded and scaled input vector is stored alongside
(`model_input_values`), so the raw-sensor → network-input transformation is
auditable. Shown in `notebooks/03_ANN_Experiments.ipynb` §5.

---

## 10. Final ANN evaluation

The selected configuration is retrained from scratch with the fixed seed, the
threshold is frozen, and the test split is scored **once**. The conventional 0.5
row is computed on the identical model and samples for comparability only.

<!-- AUTOGEN:ann_final -->
| Threshold | Accuracy | Precision (1) | Recall (1) | F1 (1) | ROC-AUC | Confusion matrix |
|:---|---:|---:|---:|---:|---:|---:|
| **0.33** (operational) | 0.9760 | 0.7419 | 0.4510 | 0.5610 | 0.9665 | {'tn': 1441, 'fp': 8, 'fn': 28, 'tp': 23} |
| 0.50 (comparability only) | 0.9767 | 0.8333 | 0.3922 | 0.5333 | 0.9665 | {'tn': 1445, 'fp': 4, 'fn': 31, 'tp': 20} |

Model: MEDIUM, lr = 0.01, strategy `none`, 2,689 parameters, 40 epochs. Evaluated on the test set **once**, after model and threshold selection were frozen.

_Generated by `scripts/generate_docs.py` from `results/ann/final_evaluation.json`, `results/ann/final_test_evaluation.txt` on 2026-12-10 13:02 UTC._
<!-- /AUTOGEN:ann_final -->

**Reading the accuracy honestly.** 0.9760 looks excellent and is not. The test
set has 51 failures; the model catches 23 and **misses 28** — it detects 45 % of
the failures that actually occur. Accuracy is high because 1,449 of the 1,500
rows are non-failures and 1,441 of those are correctly classified. The threshold
shift from 0.5 to 0.33 improves recall (0.3922 → 0.4510) and F1 (0.5333 →
0.5610) on the same model; ROC-AUC is unchanged at 0.9665 because it is
threshold-free. The honest summary is "moderate failure detection at high
accuracy", not "97.6 % reliable".

Human-readable appendix: `results/ann/final_test_evaluation.txt`. Per-class
report: `results/ann/test_classification_report.json`. Figures:
`results/ann/figures/{08,10,11,12,13}*.png`.

---

## 11. RNN data

**Split** (the assignment's slicing, no shuffling anywhere):
train = `serie[:4200]`, validation = `serie[4200:5100]`, test = `serie[5100:]`.

**Normalisation**: `mu = train.mean()`, `sigma = train.std()` → 22.0530 and
4.4029. Validation and test are transformed with these training statistics
only.

**Windowing** (`fenetrer`, completed as required):

```python
FENETRE = 48
for i in range(len(s) - fenetre):
    X.append(s[i : i + fenetre])
    y.append(s[i + fenetre])
```

`X` has shape `(samples, 48, 1)` and `y` shape `(samples,)`; 48 measurements =
8 h of history, horizon = the next measurement (10 min).

**Boundaries.** Windows are built independently inside each split. No window
mixes two splits and no target crosses a split boundary; each split therefore
yields `len(split) − fenetre` samples (4,152 / 852 / 852 at window 48). This is
the safest choice against temporal leakage and is a documented decision, not an
accident.

Source: `results/rnn/windowing_metadata.json`.

---

## 12. RNN models and results

Settings exactly as prescribed: Adam, MSE, MAE metric, 15 epochs, batch 64,
validation data supplied to `fit`, seeds fixed before each model.

| Model | Architecture | Parameters (window 48) |
|---|---|---:|
| Naive | `ŷ[t+1] = y[t]` | 0 |
| MLP | Flatten → Dense(64, ReLU) → Dense(1) | 3,201 |
| SimpleRNN | SimpleRNN(32) → Dense(1) | 1,121 |
| LSTM | LSTM(32) → Dense(1) | 4,385 |

The output layer is linear: this is regression. `model.summary()` is printed in
`notebooks/05_RNN_Training.ipynb` §2.

**Metric scale.** MAE is computed in normalised units (training-set standard
deviations) and converted to Celsius with the training sigma,
`MAE(°C) = MAE(normalised) × 4.4029`. Every CSV carries a `mae_scale` label;
`models/rnn/rnn_config.json` carries `mae_unit` plus per-model
`test_mae_normalized` and `test_mae_celsius`. No normalised value is described
as a temperature.

<!-- AUTOGEN:rnn_models -->
| Model | Parameters | Test MAE (normalised) | Test MAE (°C) | Test RMSE (normalised) | Validation MAE (normalised) | Train time (s) |
|:---|---:|---:|---:|---:|---:|---:|
| Naive | - | 0.1650 | 0.7264 | 0.2049 | 0.1579 | 0.00 |
| MLP | 3201 | 0.1292 | 0.5689 | 0.1605 | 0.1267 | 3.31 |
| SimpleRNN | 1121 | 0.1261 | 0.5551 | 0.1589 | 0.1224 | 6.74 |
| LSTM | 4385 | 0.1187 | 0.5226 | 0.1499 | 0.1170 | 11.08 |

MAE is reported in **two scales**: *normalised* (training-set standard deviations, the space the models are trained in) and *degrees Celsius* (multiply by sigma = 4.4029). Same test samples for every model (window = 48).

_Generated by `scripts/generate_docs.py` from `results/rnn/model_comparison.csv`, `results/rnn/model_comparison.json` on 2026-12-10 13:02 UTC._
<!-- /AUTOGEN:rnn_models -->

All three networks beat persistence; the LSTM is best, and the SimpleRNN reaches
almost the same error with roughly a quarter of the LSTM's parameters. The
absolute gains are modest because the generator's noise is small relative to the
daily amplitude.

---

## 13. Window-size experiments

### 13.1 Prescribed evaluation (independent windows)

A window of size `w` yields `len(split) − w` samples, so the number of test
targets (894 / 852 / 756 for 6 / 48 / 144) and their timestamps differ between
window sizes. This table is the required comparison and is preserved as-is.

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

_Generated by `scripts/generate_docs.py` from `results/rnn/window_experiments.csv`, `results/rnn/window_experiments.json` on 2026-12-10 13:02 UTC._
<!-- /AUTOGEN:rnn_windows -->

### 13.2 Additional fairness analysis (common test targets)

Scoring different windows on different targets makes MAE values not strictly
comparable. A second analysis scores every window on the **same 756 targets**
(indices 5244–5999, i.e. `test_start + 144 ≤ t < N`), so every input window lies
entirely inside the test split. Split boundaries, training-only normalisation,
training windows and model settings are unchanged; only the scored targets are
made common. The naive baseline is identical across windows by construction,
which is a direct check that the target set really is the same.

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

_Generated by `scripts/generate_docs.py` from `results/rnn/common_target_window_experiments.csv`, `results/rnn/common_target_window_experiments.json` on 2026-12-10 13:02 UTC._
<!-- /AUTOGEN:rnn_common -->

This is an **additional** analysis, not a replacement: §13.1 remains the
prescribed experiment. Chronology is never sacrificed for equal sample counts —
the common set is obtained by dropping the 96 earliest test targets, not by
letting windows cross the validation boundary.

### 13.3 Reading the results

- A 1-hour window is too short: it barely improves on persistence because it
  carries too little phase information from the 24-hour cycle.
- The 8-hour window is the strongest setting for both MLP and LSTM.
- A 24-hour window does not help: it triples the MLP input size and doubles the
  LSTM training time for a slightly worse MAE. More history dilutes the most
  recent, most informative measurements.
- Section 13.2 confirms the ordering on identical targets, so the conclusion
  does not depend on which test samples each window happened to reach.

---

## 14. Artifacts and persistence

| Artifact | Path | Content |
|---|---|---|
| Selected ANN | `models/ann/best_ann_model.keras` | operational model |
| ANN preprocessing | `models/ann/preprocessor.joblib` | fitted `ColumnTransformer` |
| ANN inputs | `models/ann/features.json` | feature order, raw columns, exclusions, target encoding |
| ANN metadata | `models/ann/training_config.json` | architecture, features, preprocessing reference, strategy, LR, threshold + rule, selection criterion + accuracy-leader, seed, validation and test metrics |
| ANN threshold trace | `results/ann/threshold_optimization.{csv,json}` | 91 candidate thresholds and their validation metrics |
| Window-48 models | `models/rnn/{mlp,simplernn,lstm}_w48.keras` | the three compared models |
| Window models | `models/rnn/*_w6.keras`, `*_w144.keras` | prescribed window experiment |
| Common-target models | `models/rnn/*_w{6,48,144}_commontarget.keras` | fairness analysis |
| RNN metadata | `models/rnn/rnn_config.json` | architecture per model, window, mean/std (training only), training settings, seed, MAE in both units |
| Provenance | `results/experiment_manifest.json` | seed, full configuration, software versions, artifact paths |

Result tables (authoritative):

| Result | Artifact |
|---|---|
| Dataset facts | `results/ann/dataset_overview.json` |
| Cleaning | `results/ann/cleaning_report.json` |
| Split shapes and rates | `results/ann/splits_overview.json` |
| Imbalance comparison | `results/ann/imbalance_strategy_comparison.csv`, `imbalance_strategy.json` |
| Nine development runs | `results/ann/ann_experiments.csv` |
| Report table | `results/ann/tables/ann_experiment_summary.csv` |
| Selection | `results/ann/selected_model.json` |
| Threshold | `results/ann/threshold_optimization.{csv,json}` |
| Final test evaluation | `results/ann/final_evaluation.json`, `final_test_evaluation.txt` |
| Per-class report | `results/ann/test_classification_report.json` |
| Validation demonstration | `results/ann/validation_prediction.json` |
| Generator and series statistics | `results/rnn/dataset_generation.json` |
| Split and window shapes | `results/rnn/windowing_metadata.json` |
| Model comparison | `results/rnn/model_comparison.{csv,json}` |
| Prescribed window grid | `results/rnn/window_experiments.{csv,json}` |
| Common-target analysis | `results/rnn/common_target_window_experiments.{csv,json}` |

No model is saved without what is needed to use it: `training_config.json`
references `preprocessor.joblib`, lists the exact input feature order and
records the threshold to apply to the sigmoid output.
`scripts/verify_artifacts.py` reloads every model and re-derives its metrics.

---

## 15. Automated tests

`pytest tests -q`. Coverage by requirement:

| Area | Tests |
|---|---|
| Data | dimensions (10,000 × 14), exact target composition (339 failures), feature selection disjoint from identifiers and leakage labels, target separated from inputs, split sizes 7000/1500/1500, disjoint UDI sets, class rate preserved |
| Preprocessing | cleaning no-op, imputation, duplicate removal, one-hot columns, unseen category, scaler fitted on train (stored means vs dataset means), train standardisation, val/test transformed with train parameters, oversampling balances only training, class-weight formula |
| ANN | three distinct architectures, sigmoid output, `(n,1)` output shape, probabilities in [0,1], decision rule, metric consistency, learning, serialisation round-trip, Adam + BCE, persisted artifact loadable |
| ANN selection policy | validation-F1 selection beats an accuracy-leading low-recall model; recall then parameter-count tie-breaks; accuracy-leader reported; development experiment exposes no test metric; oversampling and class weights use training labels only; saved feature order matches the preprocessor; persisted metadata complete with `test_set_used = false` |
| ANN threshold policy | candidate grid contains 0.5 and is monotone; optimisation maximises validation F1 on a hand-checkable case; deterministic function of validation data only |
| RNN | exact length 6000, reproducibility, exact match to the prescribed formula, plausible statistics, chronological split, time order preserved, train-only normalisation, zero-mean unit-std training, window shapes for 6/48/144, `fenetrer` index correctness, one-step horizon, short-series error, naive baseline formula, output shape, MLP parameter formula, recurrent layer presence, linear output, compile settings, serialisation round-trip |
| RNN common targets | common start keeps every window inside the test split; window-independent sample count; identical targets; only past observations in inputs; train/validation untouched; chronology preserved; inverse normalisation returns Celsius |
| Results consistency | summary table equals source experiments; selection metadata equals final evaluation; RNN tables carry both scales; documentation tables reproduce the CSV values; provenance manifest exists |

---

## 16. Reproduction

Windows Git Bash with the project `.venv` (Python 3.14.3 verified):

```bash
py -3 -m venv .venv
.venv/Scripts/python.exe -m pip install \
    tensorflow keras scikit-learn imbalanced-learn \
    pandas numpy PyYAML matplotlib seaborn joblib \
    pytest nbformat nbconvert ipykernel

.venv/Scripts/python.exe scripts/run_ann_pipeline.py    # Phase 1 + Phase 2
.venv/Scripts/python.exe scripts/run_rnn_pipeline.py    # models, windows, common targets
.venv/Scripts/python.exe scripts/generate_docs.py       # tables + manifest from artifacts
.venv/Scripts/python.exe -m pytest tests -q             # test suite
.venv/Scripts/python.exe scripts/verify_artifacts.py    # reload and re-derive
```

Optional routes: `scripts/finalize_ann.py` reruns only Phase 2 from an existing
`ann_experiments.csv`; `scripts/build_notebooks.py` regenerates the six
notebooks (then execute them with `nbconvert`).

The dependency set, installed explicitly because the repository no longer ships
a `requirements.txt`:

| Package | Used for | Version in the recorded run |
|---|---|---|
| `tensorflow`, `keras` | ANN and RNN models | 2.22.0 / 3.16.0 |
| `scikit-learn` | Split, encoder, scaler, metrics | 1.9.1 |
| `imbalanced-learn` | Random oversampling | 0.14.2 |
| `pandas`, `numpy` | Data handling and arrays | 3.1.2 / 2.5.5 |
| `PyYAML` | `config.yaml` | see manifest |
| `matplotlib`, `seaborn` | Figures | see manifest |
| `joblib` | Preprocessor persistence | see manifest |
| `pytest` | Test suite | see manifest |
| `nbformat`, `nbconvert`, `ipykernel` | Notebook build and execution | see manifest |

Environment used: Windows 11, CPU only, Python 3.14.3, TensorFlow 2.22.0,
Keras 3.16.0, scikit-learn 1.9.1, pandas 3.1.2, NumPy 2.5.5, seed 42.
`results/experiment_manifest.json` records these versions automatically.

**Not verified:** a clean virtual-environment install on a second machine, a
Linux/macOS run, and multi-seed variance. Determinism within seed 42 is
verified; wall-clock training time varies with machine load and is reported as
an environment measurement, not a model property.

---

## 17. Methodological corrections applied

An earlier version of the pipeline scored all nine candidates on the test split,
selected on validation accuracy and used a fixed 0.5 threshold. Those defects
were corrected. The archived pre-correction numbers are preserved here (their
raw tables were removed during cleanup, so this table is the record):

| Item | Before | After |
|---|---|---|
| Selection rule | validation accuracy | validation F1 (then recall, accuracy, loss, parameters) |
| Selected model | MEDIUM, lr 0.01, 2,689 parameters | unchanged |
| Test metrics for candidates | yes, all nine | no — validation only |
| Decision threshold | 0.5 (fixed) | 0.33 (validation F1) |
| Test accuracy | 0.9767 | 0.9760 |
| Test precision (failure) | 0.8333 | 0.7419 |
| Test recall (failure) | 0.3922 | **0.4510** |
| Test F1 (failure) | 0.5333 | **0.5610** |
| Test ROC-AUC | 0.9665 | 0.9665 |
| Confusion matrix | tn 1445, fp 4, fn 31, tp 20 | tn 1441, fp 8, fn 28, tp 23 |

The corrected evaluation also reports the same model at 0.5: accuracy 0.9767,
precision 0.8333, recall 0.3922, F1 0.5333 — identical to the archived values.
That cross-check shows the improvement comes from the validation-selected
threshold, not from training noise.

Other corrections: the imbalance study and the model grid now share one
criterion; the RNN window sizes are additionally compared on identical test
targets while the prescribed experiment is preserved; normalised and Celsius MAE
are labelled everywhere; documentation tables are generated from artifacts
instead of being copied by hand.

---

## 18. Limitations

The main limitations: single seed (no across-seed intervals), ANN recall 0.4510
with 28 of 51 failures missed, no cost-weighted threshold, no calibration
analysis, no failure-mode breakdown, and a synthetic, stationary RNN series with
a strong naive baseline. Full discussion and future work:
[`LIMITATIONS_AND_FUTURE_WORK.md`](LIMITATIONS_AND_FUTURE_WORK.md).

---

## 19. Module, script and notebook reference

### 19.1 Source modules

| Module | Responsibility | Key objects |
|---|---|---|
| `src/config.py` | Project root, `config.yaml` loading, `CFG`/`SEED`, directory creation, seeding (Python, NumPy, TensorFlow with op determinism), JSON IO, headless matplotlib theme | `PROJECT_ROOT`, `DIRS`, `CFG`, `SEED`, `ensure_dirs`, `resolve`, `set_global_seeds`, `save_json`, `load_json`, `setup_matplotlib` |
| `src/data/load_ann_data.py` | Download / extract / reuse the AI4I CSV, describe it factually, validate the feature list | `TARGET`, `download_dataset`, `dataset_overview`, `select_features` |
| `src/data/temperature.py` | Prescribed generator, verbatim, plus CSV persistence | `generate_series`, `generate_and_save` |
| `src/preprocessing/ann_preprocessing.py` | Cleaning, stratified split, encoder + scaler fitted on train, imbalance helpers, persistence | `Splits`, `PreparedData`, `clean_dataset`, `split_dataset`, `build_preprocessor`, `prepare`, `class_weight_mapping`, `random_oversample`, `distribution`, `save_preprocessor`, `load_preprocessor`, `save_splits` |
| `src/preprocessing/rnn_preprocessing.py` | Chronological split, training-only normalisation, `fenetrer`, naive baseline, common-target alignment | `Normalization`, `chronological_split`, `fit_normalization`, `fenetrer`, `RNNData`, `build_rnn_data`, `test_split_bounds`, `common_target_indices`, `common_test_windows`, `build_common_target_data`, `naive_forecast_mae`, `describe_windowing` |
| `src/ann/models.py` | The three dense architectures, Adam + BCE compilation | `ARCHITECTURES`, `build_ann`, `compile_ann`, `build_and_compile`, `describe_architecture` |
| `src/ann/train.py` | One training run: strategy arrays, early stopping, metrics, in-memory probabilities and history | `run_experiment`, `flatten_record` |
| `src/ann/experiments.py` | Imbalance study, 9-run grid, validation-only selection, report table | `run_imbalance_study`, `run_learning_rate_grid`, `select_best`, `format_comparison_table` |
| `src/ann/threshold.py` | Validation-only threshold search and trace | `candidate_thresholds`, `optimize_threshold` |
| `src/ann/evaluate.py` | Retrain, freeze threshold, one test evaluation, persistence, demonstration | `final_evaluation`, `load_saved_model`, `load_saved_preprocessor` |
| `src/rnn/models.py` | MLP / SimpleRNN / LSTM with a linear output, Adam + MSE | `MODEL_TYPES`, `build_series_model`, `compile_series_model`, `build_and_compile` |
| `src/rnn/train.py` | Training and scoring of one forecaster | `train_series_model` |
| `src/rnn/experiments.py` | Model comparison, window grid, common-target analysis, model and figure persistence | `run_model_comparison`, `run_window_experiments`, `run_common_target_window_experiments` |
| `src/evaluation/metrics.py` | Prediction → metric dictionaries | `binary_metrics`, `classification_report_dict`, `regression_metrics` |
| `src/evaluation/plots.py` | All figures, each returning its saved path | `plot_*` |

### 19.2 Scripts

| Script | Kind | Reads | Writes |
|---|---|---|---|
| `scripts/run_ann_pipeline.py` | Entry point (8 steps) | raw CSV (downloads if absent) | `data/processed/ann_splits/`, `models/ann/`, `results/ann/` |
| `scripts/finalize_ann.py` | Entry point (Phase 2 only) | `results/ann/ann_experiments.csv`, raw CSV | the same ANN artifacts except the grid |
| `scripts/run_rnn_pipeline.py` | Entry point (6 steps) | `config.yaml` | `data/generated/`, `models/rnn/`, `results/rnn/` |
| `scripts/generate_docs.py` | Helper | `results/`, `models/rnn/rnn_config.json` | this document's `AUTOGEN` blocks, `results/experiment_manifest.json` |
| `scripts/build_notebooks.py` | Helper | — | `notebooks/*.ipynb` (unexecuted) |
| `scripts/verify_artifacts.py` | Verification | `models/`, `data/`, `results/` | nothing; exits non-zero on mismatch |

### 19.3 Notebooks

| Notebook | Content | Modules reused |
|---|---|---|
| `01_ANN_Data_Exploration.ipynb` | Source, dimensions, dtypes, missing values, duplicates, statistics, feature selection, imbalance, correlations, outliers, cleaning, figures | `load_ann_data`, `ann_preprocessing`, `plots` |
| `02_ANN_Training.ipynb` | Split, train-only encoder/scaler with verification, imbalance study, three `model.summary()`, training, curves, validation metrics | `ann_preprocessing`, `ann.experiments`, `ann.train`, `ann.models`, `plots` |
| `03_ANN_Experiments.ipynb` | 9 experiments, accuracy vs parameters, heatmap, selection, threshold, validation instance, final test | `ann.experiments`, `ann.evaluate`, `ann.threshold`, `metrics` |
| `04_RNN_Temperature_Data.ipynb` | Generator, chronological split, normalisation, `fenetrer` demo, shapes, naive baseline, figures | `temperature`, `rnn_preprocessing`, `plots` |
| `05_RNN_Training.ipynb` | Three `model.summary()`, training, required comparison table, curves, predictions | `rnn.models`, `rnn.experiments`, `plots` |
| `06_RNN_Window_Experiments.ipynb` | Windows 6 / 48 / 144, pivot table, per-window predictions, common-target analysis | `rnn.experiments`, `plots` |

All 50 code cells carry saved outputs and none raised an error; the notebooks
hold no training logic, so a notebook figure equals the pipeline result.

---

## 20. Provenance

Every table above that reports experiment values is written by
`scripts/generate_docs.py` from the persisted CSV/JSON artifacts (the `AUTOGEN`
markers). The same script writes `results/experiment_manifest.json` with the
seed, full configuration, software versions and artifact paths. A consistency
test fails if a generated table stops reproducing its source CSV.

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
| Generated at | 2026-12-10 13:02 UTC |
| Platform | Windows-11-10.0.26300-SP0 |
<!-- /AUTOGEN:provenance -->
