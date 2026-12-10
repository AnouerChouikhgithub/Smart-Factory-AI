# Smart Factory AI — ANN Predictive Maintenance + RNN Temperature Forecasting

A reproducible machine-learning study in two independent parts, built for the
*Projet IA* assignment:

* **Part 1 — ANN (predictive maintenance).** Binary classification of
  `Machine failure` on the public **AI4I 2020** dataset: three network sizes,
  nine architecture × learning-rate experiments, an evidence-based imbalance
  study, **validation-F1 model selection**, a **validation-selected decision
  threshold**, a real validation-instance demonstration, and one final test
  evaluation.
* **Part 2 — RNN (temperature forecasting).** The assignment's 6,000-point IoT
  temperature series, generated verbatim, with a chronological 70/15/15 split,
  training-only normalisation, sliding windows, the naive baseline and an
  **MLP / SimpleRNN / LSTM** comparison plus window-size experiments
  (6 / 48 / 144) and an additional common-target fairness analysis.

Every number in this repository was produced by executing the code in this
repository, and every result table in the documentation is generated from the
persisted artifacts rather than typed by hand.

---

## 1. Overview

| | |
|---|---|
| **Task 1** | Binary classification — will this machine fail? |
| **Task 2** | One-step-ahead regression — what will the temperature sensor read next? |
| **Data 1** | [AI4I 2020 Predictive Maintenance](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset), UCI ID 601, 10,000 × 14, 339 failures (3.39 %) |
| **Data 2** | Synthetic IoT series from the assignment formula, 6,000 points, 10-minute sampling |
| **Stack** | Python 3.14.3, TensorFlow 2.22.0 / Keras 3.16.0, scikit-learn 1.9.1, pandas 3.1.2 |
| **Entry points** | `scripts/run_ann_pipeline.py`, `scripts/run_rnn_pipeline.py`, six notebooks |
| **Verification** | 80 automated tests + a reload-and-recompute artifact check |

## 2. Purpose and motivation

Predictive maintenance is where a factory most directly benefits from machine
learning: a failure detected early becomes a planned intervention instead of an
unplanned stop. Two properties of the problem shape the design:

1. **Failures are rare.** With a 3.39 % failure rate, always predicting "no
   failure" already scores 96.6 % accuracy. Accuracy therefore cannot be the
   objective, and the project selects and thresholds its model on the failure
   class.
2. **Sensor data are ordered in time.** A feed-forward network sees a flattened
   window with no notion of order; a recurrent network carries a hidden state
   that summarises the past. Part 2 measures whether that helps.

## 3. Academic assignment context

The specification is `Projet_IA_Sujet (2).pdf` in the repository root (2 pages,
French). It prescribes exactly two exercises: a supervised classification study
on a dataset of your choice (with a stated imbalance policy and a
learning-rate/architecture comparison) and a time-series exercise on a simulated
temperature series (reproduce the generator, complete the sliding-window
function, compare MLP / SimpleRNN / LSTM, then vary the window size). The
requirement-by-requirement mapping is in
[`docs/ACADEMIC_REQUIREMENTS_COMPLIANCE.md`](docs/ACADEMIC_REQUIREMENTS_COMPLIANCE.md).

## 4. Objectives

1. Build a leakage-free classification pipeline for a rare-event industrial
   problem and report its real detection performance, not its accuracy alone.
2. Choose model and decision threshold from validation data only, and score the
   test split exactly once.
3. Reproduce the prescribed temperature generator exactly and show whether
   recurrence improves one-step forecasting over persistence.
4. Keep every claim traceable to a persisted artifact and every result
   regenerable from the code.

## 5. Two independent machine-learning experiments

| | Part 1 — ANN | Part 2 — RNN |
|---|---|---|
| Question | Failure or no failure? | What is the next temperature? |
| Input | One table row of six machine signals | A window of 48 past measurements |
| Output | Probability of failure → decision | One temperature value |
| Loss | Binary cross-entropy | Mean squared error |
| Primary metric | F1 and recall of the failure class | MAE (normalised, and °C) |
| Models | SMALL / MEDIUM / LARGE dense networks | Naive, MLP, SimpleRNN, LSTM |

The two studies share a methodology, not a data flow: they are separate
pipelines that both decide on validation data and open the test split once.

## 6. Dataset origins and provenance

### 6.1 Part 1 — AI4I 2020 Predictive Maintenance (UCI, ID 601)

UCI stands for the **University of California, Irvine**, a public research
university in Irvine, California, USA. The UCI Machine Learning Repository is a
dataset archive hosted there. AI4I 2020 is published *through* that repository;
UCI hosts the dataset, it did not create it. The dataset is attributed to
**Stephan Matzka (2020)**.

| Property | Value |
|---|---|
| Official page | <https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset> |
| DOI | `10.24432/C5HS5C` |
| Attribution | Matzka, S. (2020) |
| Nature | Synthetic dataset built to represent an industrial predictive-maintenance scenario |
| Size | 10,000 records × 14 original columns |
| Failures | 339 records labelled `Machine failure = 1` (3.39 %) |
| Local path | `data/raw/ai4i2020.csv`, stored unmodified |

**Download mechanism** (traced in `src/data/load_ann_data.py`):

| Step | Detail |
|---|---|
| Trigger | `download_dataset(force=False)`, called by the ANN pipeline, the tests, and `finalize_ann.py` |
| Reuse | If `data/raw/ai4i2020.csv` exists and `force` is false, the CSV is read directly — no network call |
| URL | `https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip` (from `config.yaml → data.ann_url`) |
| Transport | `urllib.request.urlopen`, 120 s timeout, archive kept in memory |
| Format | ZIP archive; when a download really happens the archive is also kept inside `data/raw/` as `ai4i.zip` (absent here, because the CSV already existed, and git-ignored) |
| Extraction | The first member whose name ends in `.csv` is extracted and written to `data/raw/ai4i2020.csv`; an archive without a CSV raises `RuntimeError` |
| Validation | `dataset_overview` records dimensions, dtypes, missing-value counts, duplicate count, target distribution; `select_features` raises if a configured feature is absent from the data or overlaps the excluded set |

This is the only network access in the project. Nothing else is downloaded.

### 6.2 Part 2 — synthetic IoT temperature series (local generator)

This dataset is **not** downloaded from UCI or any other provider. It is
generated locally from the formula prescribed in the assignment:

```python
np.random.seed(42)
N = 6000
t = np.arange(N)
serie = (22
         + 6.0 * np.sin(2 * np.pi * t / 144)
         + 1.5 * np.sin(2 * np.pi * t / (144 * 7))
         + np.random.normal(0, 0.6, N))
```

The implementation is `src/data/temperature.py::generate_series`; all constants
live in `config.yaml → rnn`, which the function reads. The formula is reproduced
exactly, including `np.random.seed` immediately before the noise draw, so the
sequence is bit-reproducible.

| Parameter | Value | Meaning |
|---|---|---|
| Observations | 6,000 | ≈ 41.7 days of data |
| Sampling interval | 10 minutes | 144 measurements per day |
| Base temperature | 22.0 °C | Mean level |
| Daily component | amplitude 6.0 °C, period 144 samples | One cycle per day |
| Weekly component | amplitude 1.5 °C, period 1,008 samples | One cycle per week |
| Noise | Gaussian, σ = 0.6 °C | Random measurement error |
| Seed | 42 | Fixed for reproducibility |
| Output | `data/generated/temperature_series.csv` | Columns `index`, `timestamp_minutes`, `temperature` |

Why synthetic: the assignment defines the process, so the ground truth is known
exactly. That isolates the modelling question ("can a recurrent network learn
temporal structure?") from data-acquisition problems. Because the series is
synthetic and stationary, **its MAE must not be presented as validation on real
industrial sensor data.**

### 6.3 Dataset comparison

| Property | ANN dataset | RNN dataset |
|---|---|---|
| Purpose | Predictive maintenance (failure detection) | Temperature forecasting |
| Origin | UCI Machine Learning Repository, ID 601 | Generated locally by this project |
| Original attribution | Stephan Matzka (2020) | The assignment's prescribed formula |
| Type | Synthetic industrial tabular dataset | Synthetic time series |
| Size | 10,000 records × 14 columns | 6,000 observations |
| Sampling | One row per observation | One measurement every 10 minutes |
| Main task | Binary classification | One-step regression |

## 7. ANN predictive-maintenance methodology

1. **Clean.** Exact duplicates dropped (ignoring `UDI`); numeric gaps filled with
   the median, `Type` with the mode. On the genuine dataset this is a verified
   no-op (0 missing, 0 duplicate).
2. **Split.** Two-stage stratified cut — 70/30, then 50/50 of the remainder —
   giving 7,000 / 1,500 / 1,500 rows with 237 / 51 / 51 failures. Membership is
   saved to `data/processed/ann_splits/{train,val,test}.csv`.
3. **Encode and scale.** One-hot for `Type`, `StandardScaler` for the five
   physical variables, both in a `ColumnTransformer` **fitted on the training
   split only**. Six raw inputs become eight network inputs.
4. **Leakage control.** `UDI` and `Product ID` are identifiers; `TWF`, `HDF`,
   `PWF`, `OSF`, `RNF` describe the failure itself and would leak the answer.
   All seven are excluded, and `select_features` raises if a configured feature
   overlaps them.
5. **Imbalance study.** `none`, `class_weight`, `random_oversampling` are trained
   with identical settings and compared on validation F1.
6. **Grid.** 3 architectures × 3 learning rates = 9 runs, scored on training and
   validation data only.
7. **Selection.** Highest validation F1 of the failure class, then validation
   recall, accuracy, lowest validation loss, then fewest parameters.
8. **Threshold.** 91 candidates in [0.05, 0.95] applied to validation
   probabilities; the winner maximises validation F1.
9. **Final evaluation.** The selected configuration is retrained from scratch,
   the threshold is frozen, and the test split is scored once. The same model is
   also reported at 0.5 for comparability.

## 8. RNN temperature-forecasting methodology

1. **Generate** the 6,000-point series (seed 42).
2. **Split chronologically** — `serie[:4200]`, `serie[4200:5100]`,
   `serie[5100:]`. No shuffling anywhere.
3. **Normalise** with the training mean and standard deviation only
   (μ = 22.0530 °C, σ = 4.4029 °C).
4. **Window** with the completed `fenetrer`: `X[i] = s[i:i+48]`,
   `y[i] = s[i+48]`. Windows are built inside each split, so no window crosses a
   boundary and no target uses later history.
5. **Baseline.** Naive persistence (`ŷ[t+1] = y[t]`) on the same test samples.
6. **Compare** MLP, SimpleRNN and LSTM at window 48 (15 epochs, batch 64, Adam,
   MSE).
7. **Vary the window** — 6, 48, 144 measurements (1 h, 8 h, 24 h) for MLP and
   LSTM.
8. **Fairness re-check.** Rescore every window on the identical 756 test target
   timestamps so the MAE values are directly comparable.

## 9. Architecture overview

```
ANN pipeline (Part 1)
  UCI archive ──► data/raw/ai4i2020.csv ──► clean ──► stratified 70/15/15
      ──► one-hot + standardise (fit on train) ──► imbalance study (val)
      ──► 9 runs (val only) ──► select on val F1 ──► threshold on val probs
      ──► retrain ──► ONE test evaluation ──► metrics, figures, models, metadata

RNN pipeline (Part 2)
  assignment formula ──► 6,000 points ──► chronological 70/15/15
      ──► normalise (train only) ──► windows of 48 ──► naive baseline
      ──► MLP / SimpleRNN / LSTM ──► windows 6/48/144
      ──► common-target re-check ──► metrics, figures, models, metadata
```

Component relationships:

```
config.yaml ──► src/config.py ──► every module (paths, seed, hyperparameters)
src/ ─────────► scripts/ (pipelines) and notebooks/ (presentation only)
scripts/ ─────► data/, models/, results/
results/ ─────► scripts/generate_docs.py ──► docs/TECHNICAL_DOCUMENTATION.md
results/ ─────► presentation/assets/charts (already rendered PNGs)
tests/ ───────► reads data/ and results/, asserts on src/ behaviour
```

## 10. Repository structure

156 tracked files.

```
Smart-Factory-AI/
├── config.yaml                   # seed, splits, features, architectures, learning rates, windows
├── README.md                     # this file
├── Projet_IA_Sujet (2).pdf       # assignment specification
├── data/
│   ├── raw/ai4i2020.csv          # unmodified UCI dataset
│   ├── processed/ann_splits/     # exact train / val / test membership
│   └── generated/temperature_series.csv
├── notebooks/                    # 01–06, executed with outputs
├── src/
│   ├── config.py
│   ├── data/                     # load_ann_data.py, temperature.py
│   ├── preprocessing/            # ann_preprocessing.py, rnn_preprocessing.py
│   ├── ann/                      # models, train, experiments, threshold, evaluate
│   ├── rnn/                      # models, train, experiments
│   └── evaluation/               # metrics.py, plots.py
├── scripts/                      # 2 pipeline runners + finalize, docs, notebooks, verifier
├── models/ann/                   # selected model + preprocessor + metadata
├── models/rnn/                   # 13 .keras models + rnn_config.json
├── results/ann/                  # CSV/JSON tables + 12 figures
├── results/rnn/                  # CSV/JSON tables + 22 figures
├── results/experiment_manifest.json
├── tests/                        # 7 test modules, 80 tests
├── presentation/
│   ├── Smart_Factory_AI_Presentation.pptx
│   ├── SPEAKER_SCRIPT.md
│   ├── assets/charts/            # 6 charts used by the deck
│   ├── assets/photography/       # 3 photographs
│   └── audio/                    # full narration + 13 per-slide MP3s + manifest
└── docs/                         # technical reference, compliance, limitations
```

There is **no `requirements.txt`** in the current tree: it was removed during
the last repository cleanup. The exact dependency set and the versions in use
are listed in §18 and recorded in `results/experiment_manifest.json`.

## 11. Directory responsibilities

| Path | Responsibility | Written by |
|---|---|---|
| `data/raw/` | Untouched source data; never edited by hand | `download_dataset` |
| `data/processed/ann_splits/` | The exact rows behind every ANN metric (UDI, target, six inputs) | `save_splits` (ANN pipeline) |
| `data/generated/` | The synthetic temperature series | `generate_and_save` |
| `src/` | All computation: loading, preprocessing, models, training, evaluation, plotting | — |
| `scripts/` | Entry points and maintenance utilities; thin wrappers over `src/` | — |
| `notebooks/` | Presentation and narrative; imports `src/`, contains no training logic | `scripts/build_notebooks.py` |
| `models/` | Trained weights plus the metadata needed to reuse them (feature order, preprocessor, threshold, seed) | ANN/RNN pipelines |
| `results/` | Every metric as CSV/JSON, plus figures; the authority for the documentation | ANN/RNN pipelines, `generate_docs.py` |
| `tests/` | Executable claims about data, preprocessing, models, selection policy and artifact consistency | — |
| `presentation/` | Final academic deliverable (deck, script, audio, chart assets) | prepared outside the pipelines |
| `docs/` | Technical reference, compliance matrix, limitations | `generate_docs.py` rewrites the tables |

## 12. Source module reference

All modules import configuration from `src/config.py`, so one `config.yaml`
drives every experiment and no path is hardcoded.

| Module | Responsibility | Key public objects |
|---|---|---|
| `src/config.py` | Resolve the project root, load `config.yaml` once, expose `CFG` and `SEED`, create output directories, seed Python/NumPy/TensorFlow, read and write JSON, configure a headless matplotlib | `PROJECT_ROOT`, `DIRS`, `CFG`, `SEED`, `ensure_dirs`, `resolve`, `set_global_seeds`, `save_json`, `load_json`, `setup_matplotlib` |
| `src/data/load_ann_data.py` | Acquire the AI4I CSV (download, extract, or reuse), describe it factually, and return the validated predictive feature list | `TARGET`, `download_dataset`, `dataset_overview`, `select_features` |
| `src/data/temperature.py` | Generate the prescribed temperature series and persist it as CSV | `generate_series`, `generate_and_save` |
| `src/preprocessing/ann_preprocessing.py` | Clean, split, encode, scale, resample and persist the ANN data | `Splits`, `PreparedData`, `clean_dataset`, `split_dataset`, `build_preprocessor`, `prepare`, `class_weight_mapping`, `random_oversample`, `distribution`, `save_preprocessor`, `load_preprocessor`, `save_splits` |
| `src/preprocessing/rnn_preprocessing.py` | Chronological split, training-only normalisation, sliding windows, naive baseline, common-target alignment | `Normalization`, `chronological_split`, `fit_normalization`, `fenetrer`, `RNNData`, `build_rnn_data`, `test_split_bounds`, `common_target_indices`, `common_test_windows`, `build_common_target_data`, `naive_forecast_mae`, `describe_windowing` |
| `src/ann/models.py` | Build the three dense architectures and compile them with Adam + binary cross-entropy | `ARCHITECTURES`, `build_ann`, `compile_ann`, `build_and_compile`, `describe_architecture` |
| `src/ann/train.py` | Train one configuration; apply an imbalance strategy to training arrays only; return metrics, history and in-memory probabilities | `run_experiment`, `flatten_record` |
| `src/ann/experiments.py` | Orchestrate the imbalance study, the 9-run grid and validation-only selection | `run_imbalance_study`, `run_learning_rate_grid`, `select_best`, `format_comparison_table` |
| `src/ann/threshold.py` | Search the threshold grid on validation probabilities and return the trace | `candidate_thresholds`, `optimize_threshold` |
| `src/ann/evaluate.py` | Retrain the selection, freeze the threshold, score the test split once, persist model, preprocessor, splits, figures and metadata | `final_evaluation`, `load_saved_model`, `load_saved_preprocessor` |
| `src/rnn/models.py` | Build MLP / SimpleRNN / LSTM with a linear output and compile with Adam + MSE | `MODEL_TYPES`, `build_series_model`, `compile_series_model`, `build_and_compile` |
| `src/rnn/train.py` | Train and score one forecasting model; return normalised MAE, MSE, RMSE and R² | `train_series_model` |
| `src/rnn/experiments.py` | Run the model comparison, the prescribed window grid and the common-target analysis; save models and figures | `run_model_comparison`, `run_window_experiments`, `run_common_target_window_experiments` |
| `src/evaluation/metrics.py` | Turn predictions into metric dictionaries: accuracy/precision/recall/F1/ROC-AUC/confusion matrix, or MAE/MSE/RMSE/R² | `binary_metrics`, `classification_report_dict`, `regression_metrics` |
| `src/evaluation/plots.py` | Draw and save every figure (EDA, training curves, confusion matrix, ROC, probabilities, series, predictions, window comparison) | `plot_*` functions returning the PNG path |

Directory-level behaviour — inputs, outputs and the reason each choice was made —
is in [`docs/TECHNICAL_DOCUMENTATION.md`](docs/TECHNICAL_DOCUMENTATION.md).

## 13. Scripts

| Script | Role | Reads | Writes | Run when |
|---|---|---|---|---|
| `scripts/run_ann_pipeline.py` | Part 1 entry point, 8 steps: download → EDA → clean/split/prepare → imbalance study → 9-run grid → selection → retrain + threshold → single test evaluation | `data/raw/ai4i2020.csv` (downloads it if absent) | `data/processed/ann_splits/`, `models/ann/`, `results/ann/` | You want the complete ANN study |
| `scripts/finalize_ann.py` | Resumes Phase 2 from an existing `results/ann/ann_experiments.csv` (no retraining of the nine runs) | that CSV + the raw CSV | same ANN artifacts except the grid | The nine runs already exist and you changed only threshold/selection code |
| `scripts/run_rnn_pipeline.py` | Part 2 entry point, 6 steps: generate → split/window → comparison → window grid → common-target analysis → done | `config.yaml` | `data/generated/`, `models/rnn/`, `results/rnn/` | You want the complete RNN study |
| `scripts/generate_docs.py` | Rewrites the `AUTOGEN` tables in `docs/TECHNICAL_DOCUMENTATION.md` from CSV/JSON, and rewrites `results/experiment_manifest.json` | `results/ann/`, `results/rnn/`, `models/rnn/rnn_config.json` | `docs/TECHNICAL_DOCUMENTATION.md`, `results/experiment_manifest.json` | After either pipeline, to refresh tables and provenance |
| `scripts/build_notebooks.py` | Regenerates the six `.ipynb` files from Python source; notebooks contain no training logic | — | `notebooks/*.ipynb` (unexecuted) | You changed notebook content in the generator |
| `scripts/verify_artifacts.py` | Reloads the ANN model + preprocessor and every RNN model, recomputes metrics from persisted data, and exits non-zero on any mismatch | `models/`, `data/`, `results/` | nothing (prints a report) | You want to prove the saved artifacts still reproduce the recorded numbers |

Each pipeline is deterministic at seed 42 and regenerates everything under
`results/` and `models/` for its part.

## 14. Notebooks

The notebooks import `src/` modules; no notebook re-implements training. They
were generated by `scripts/build_notebooks.py` and executed with `nbconvert`, so
all 50 code cells carry outputs and none raised an error.

| Notebook | Purpose | Reuses |
|---|---|---|
| `01_ANN_Data_Exploration.ipynb` | Source, dimensions, dtypes, missing values, duplicates, descriptive statistics, feature selection, class balance, correlations, IQR outliers, cleaning report, saved figures | `load_ann_data`, `clean_dataset`, `plots` |
| `02_ANN_Training.ipynb` | Stratified split, train-only encoder/scaler (with the train mean/std check), imbalance study, `model.summary()` for the three architectures, training of the selected model, curves, validation metrics | `ann_preprocessing`, `ann.experiments`, `ann.train`, `ann.models`, `plots` |
| `03_ANN_Experiments.ipynb` | The 9 experiments, accuracy-vs-parameters and heatmap figures, validation-F1 selection, threshold policy, a real validation instance, the single final test evaluation | `ann.experiments`, `ann.evaluate`, `ann.threshold`, `metrics` |
| `04_RNN_Temperature_Data.ipynb` | Generator, chronological split with a continuity check, training-only normalisation, `fenetrer` demo, window shapes, naive baseline, split figures | `temperature`, `rnn_preprocessing`, `plots` |
| `05_RNN_Training.ipynb` | The three prescribed models (`model.summary()`), training, the required comparison table, curves and prediction figures | `rnn.models`, `rnn.experiments`, `plots` |
| `06_RNN_Window_Experiments.ipynb` | Windows 6 / 48 / 144, the pivot table, per-window predictions, then the common-target fairness analysis | `rnn.experiments`, `plots` |

Notebook text is in French (the assignment language); code, comments and all
repository documentation are in English.

## 15. Models and saved artifacts

**ANN — final deliverable**

| File | Role |
|---|---|
| `models/ann/best_ann_model.keras` | The operational model: MEDIUM (64 → 32), 2,689 parameters, lr 0.01, no augmentation, 40 epochs |
| `models/ann/preprocessor.joblib` | Fitted `ColumnTransformer` (one-hot + scaler), required to transform raw rows |
| `models/ann/features.json` | Input feature order, raw input columns, exclusions, target encoding |
| `models/ann/training_config.json` | Architecture, strategy, threshold and its rule, selection criterion, seed, validation and test metrics |

**RNN — three model families**

| Files | Role |
|---|---|
| `models/rnn/{mlp,simplernn,lstm}_w48.keras` | The three compared models at the default window (final forecasters) |
| `models/rnn/{mlp,lstm}_w{6,144}.keras` | The prescribed window-size experiment (experimental, not the default) |
| `models/rnn/{mlp,lstm}_w{6,48,144}_commontarget.keras` | Models used for the common-target fairness analysis |
| `models/rnn/rnn_config.json` | Per-model architecture, parameter count, window, μ/σ (training only), training settings, MAE in both units |

Every `.keras` file is a Keras 3 archive. No experimental model is presented as
the operational one: the default forecaster is the window-48 LSTM, and the
window-144 and common-target variants exist only to support the analyses.

## 16. Results and generated figures

| Artifact | Content |
|---|---|
| `results/ann/dataset_overview.json` | Dimensions, dtypes, missing values, duplicates, target counts, feature list |
| `results/ann/cleaning_report.json` | Rows before/after, duplicates removed, missing values found/remaining (all no-ops here) |
| `results/ann/splits_overview.json` | Split shapes, input dimension, feature names, positive rate per split |
| `results/ann/imbalance_strategy_comparison.csv` + `.json` | The three strategies with validation metrics and the selected one |
| `results/ann/ann_experiments.csv` | The 9 development runs — **no `test_*` column** |
| `results/ann/tables/ann_experiment_summary.csv` | Report-ready version of the same nine runs |
| `results/ann/selected_model.json` | Selected configuration plus the accuracy-leading one |
| `results/ann/threshold_optimization.csv` + `.json` | All 91 candidate thresholds and the chosen one |
| `results/ann/final_evaluation.json` | Final test metrics, validation metrics, selection and threshold provenance |
| `results/ann/final_test_evaluation.txt` | The same result as a readable appendix |
| `results/ann/test_classification_report.json` | Per-class precision/recall/F1 on the test set |
| `results/ann/validation_prediction.json` | One real validation row: raw values, encoded vector, truth, prediction, probabilities |
| `results/rnn/dataset_generation.json` | Formula, constants, seed, whole-series statistics |
| `results/rnn/windowing_metadata.json` | Window, history duration, horizon, split lengths, window counts, μ/σ, boundary policy |
| `results/rnn/model_comparison.csv` + `.json` | Naive / MLP / SimpleRNN / LSTM at window 48 |
| `results/rnn/window_experiments.csv` + `.json` | The prescribed grid (6 / 48 / 144) and its target counts |
| `results/rnn/common_target_window_experiments.csv` + `.json` | The same grid on identical test targets |
| `results/experiment_manifest.json` | Seed, full configuration, software versions, artifact paths |

Figures: 12 PNGs in `results/ann/figures/` and 21 PNGs in `results/rnn/figures/`.
Six of them are copied into `presentation/assets/charts/` for the deck.

**Reading the MAE correctly.** Every RNN CSV carries `mae_scale` and both a
`test_mae` (in training-sigma units) and a `test_mae_celsius` column. The
conversion is `MAE(°C) = MAE(normalised) × 4.4029`; a normalised 0.1187 is
0.5226 °C, not "0.1187 °C".

**Validation vs test.** Validation metrics drive every decision (strategy,
architecture, learning rate, threshold). Test metrics appear once, after those
decisions are frozen. `ann_experiments.csv` cannot contain a test column, and a
test asserts that.

**Key verified results**

ANN selection (validation only): MEDIUM, lr 0.01, 2,689 parameters,
validation F1 **0.6742**. Imbalance study: `none` 0.6531 > `class_weight` 0.6190
> `random_oversampling` 0.5797, so augmentation was not applied. Threshold
**0.33**, selected on validation predictions.

| Threshold | Accuracy | Precision (1) | Recall (1) | F1 (1) | ROC-AUC | Confusion matrix |
|---|---:|---:|---:|---:|---:|---|
| **0.33** (operational) | 0.9760 | 0.7419 | 0.4510 | 0.5610 | 0.9665 | tn 1441, fp 8, fn 28, tp 23 |
| 0.50 (comparability) | 0.9767 | 0.8333 | 0.3922 | 0.5333 | 0.9665 | tn 1445, fp 4, fn 31, tp 20 |

> **Read this honestly.** Accuracy 0.9760 is a consequence of the 3.4 % failure
> rate, not proof of good detection: the model catches 23 of 51 failures and
> **misses 28**. The system is a study, not a maintenance authority.

RNN at window 48:

| Model | Parameters | Test MAE (normalised) | Test MAE (°C) |
|---|---:|---:|---:|
| Naive | — | 0.16498 | 0.7264 |
| MLP | 3,201 | 0.12921 | 0.5689 |
| SimpleRNN | 1,121 | 0.12608 | 0.5551 |
| LSTM | 4,385 | **0.11869** | **0.5226** |

Window study (normalised MAE): window 6 gives 0.1465 / 0.1466, window 48 gives
0.1292 / 0.1187, window 144 gives 0.1434 / 0.1212 for MLP / LSTM. Window 48 wins
in both the prescribed and the common-target analysis. Full tables and threshold
trace: [`docs/TECHNICAL_DOCUMENTATION.md`](docs/TECHNICAL_DOCUMENTATION.md).

## 17. Testing and verification

```bash
.venv/Scripts/python.exe -m pytest tests -q          # 80 tests
.venv/Scripts/python.exe scripts/verify_artifacts.py # reload models, re-derive metrics
```

| Test module | Protects |
|---|---|
| `test_data.py` | Dimensions (10,000 × 14), the exact 339-failure composition, feature selection disjoint from identifiers and leakage labels, split sizes, disjoint UDI sets, preserved failure rate, aligned `float32` arrays |
| `test_preprocessing.py` | Cleaning no-op and synthetic dirty input, duplicate removal, one-hot columns, unseen category, scaler fitted on train only (train means ≠ dataset means), train standardisation, val/test transformed not refitted, oversampling balancing training only, class-weight formula |
| `test_ann.py` | Three distinct architectures, single sigmoid output, `(n, 1)` shape, probabilities in [0, 1], decision rule, metric consistency, learning, serialisation round-trip, Adam + BCE, loadable persisted model |
| `test_ann_selection.py` | Validation-F1 selection beats an accuracy-leading low-recall model, recall and parameter-count tie-breaks, accuracy-leader reported, threshold grid contains 0.5 and is monotone, threshold optimisation maximises validation F1 on a hand-checkable case and depends on validation data only, no test metric in a development run, resampling/weights use training rows only, saved feature order matches the preprocessor, metadata complete with `test_set_used = false` |
| `test_rnn.py` | Length 6000, reproducibility, exact match to the prescribed formula, plausible statistics, chronological split, time order, train-only normalisation, window shapes for 6/48/144, `fenetrer` indexing, one-step horizon, short-series error, naive formula, output shape, MLP parameter formula, recurrent layers, linear output, compile settings, round-trip |
| `test_rnn_common.py` | Common start keeps every window inside the test split, window-independent sample count, identical targets, only past observations in inputs, train/validation untouched, chronology preserved, inverse normalisation returns Celsius, prescribed and common analyses stay distinct |
| `test_results_consistency.py` | Summary table equals its source CSV, selection metadata equals the final evaluation, RNN tables carry both scales, documentation tables reproduce the CSV values, provenance manifest exists |

`scripts/verify_artifacts.py` reloads `best_ann_model.keras` with its
preprocessor, recomputes the test metrics at the recorded threshold, checks that
the threshold in the metadata equals the one in `final_evaluation.json`, reloads
every RNN model (including the common-target ones) and recomputes its MAE, and
exits non-zero on any deviation beyond 2e-4.

## 18. Installation and environment

Verified environment: **Windows 11, CPU only, Python 3.14.3**. Other Python and
TensorFlow versions were not executed.

```bash
git clone https://github.com/AnouerChouikhgithub/Smart-Factory-AI.git
cd Smart-Factory-AI
py -3 -m venv .venv
.venv/Scripts/python.exe -m pip install \
    tensorflow keras scikit-learn imbalanced-learn \
    pandas numpy PyYAML matplotlib seaborn joblib \
    pytest nbformat nbconvert ipykernel
```

Linux/macOS:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install tensorflow keras scikit-learn imbalanced-learn \
    pandas numpy PyYAML matplotlib seaborn joblib \
    pytest nbformat nbconvert ipykernel
```

| Package | Used for | Version in the recorded run |
|---|---|---|
| `tensorflow`, `keras` | ANN and RNN models | 2.22.0 / 3.16.0 |
| `scikit-learn` | Split, encoder, scaler, metrics | 1.9.1 |
| `imbalanced-learn` | Random oversampling (imbalance study) | 0.14.2 |
| `pandas`, `numpy` | Data handling and arrays | 3.1.2 / 2.5.5 |
| `PyYAML` | Reading `config.yaml` | (see manifest) |
| `matplotlib`, `seaborn` | Figures | (see manifest) |
| `joblib` | Persisting the fitted preprocessor | (see manifest) |
| `pytest` | Test suite | (see manifest) |
| `nbformat`, `nbconvert`, `ipykernel` | Building and executing notebooks | (see manifest) |

`results/experiment_manifest.json` records the versions actually used for the
five core packages. The presentation was built outside this environment and its
extra tooling is not needed to run any experiment.

Notebook kernel (only for the notebooks):

```bash
.venv/Scripts/python.exe -m ipykernel install --user --name smartfactory-ai --display-name "Smart Factory AI"
```

## 19. Dataset preparation

```bash
# ANN — downloads and extracts the UCI archive on first use, then reuses the CSV
.venv/Scripts/python.exe -c "from src.data.load_ann_data import download_dataset; download_dataset()"

# RNN — regenerate the synthetic series (the RNN pipeline also does this)
.venv/Scripts/python.exe -c "from src.data.temperature import generate_and_save; generate_and_save()"
```

Both datasets are already committed, so neither command is required to
reproduce the results: they exist to restore the inputs on a fresh clone or after
`force=True`.

## 20. Running each experiment independently

```bash
# Part 1 — ANN (Phase 1 development + Phase 2 final evaluation)
.venv/Scripts/python.exe scripts/run_ann_pipeline.py

# Part 1 only, from an existing 9-run table
.venv/Scripts/python.exe scripts/finalize_ann.py

# Part 2 — RNN (comparison, window grid, common-target analysis)
.venv/Scripts/python.exe scripts/run_rnn_pipeline.py
```

The two pipelines are independent: no artifact from one is an input to the
other. Each writes only its own `models/<part>/` and `results/<part>/`.

## 21. Reproducing the complete project

```bash
.venv/Scripts/python.exe scripts/run_ann_pipeline.py
.venv/Scripts/python.exe scripts/run_rnn_pipeline.py
.venv/Scripts/python.exe scripts/generate_docs.py
.venv/Scripts/python.exe -m pytest tests -q
.venv/Scripts/python.exe scripts/verify_artifacts.py

# optional: rebuild and re-execute the notebooks
.venv/Scripts/python.exe scripts/build_notebooks.py
.venv/Scripts/python.exe -m nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=3600 \
    --ExecutePreprocessor.kernel_name=smartfactory-ai notebooks/*.ipynb
```

Per-run training times are stored with every result and are wall-clock
measurements of the recorded machine, not model properties.

## 22. Documentation generation

```bash
.venv/Scripts/python.exe scripts/generate_docs.py
```

This rewrites the nine `AUTOGEN` blocks of
`docs/TECHNICAL_DOCUMENTATION.md` from the persisted CSV/JSON artifacts and
regenerates `results/experiment_manifest.json` (seed, full configuration,
software versions, artifact paths). It writes no other file and recreates no
obsolete document. A test fails if a generated table stops reproducing its
source CSV.

## 23. Presentation deliverables

`presentation/` holds the final academic deliverable:

| File | Role |
|---|---|
| `presentation/Smart_Factory_AI_Presentation.pptx` | Final 13-slide deck (16:9) with speaker notes |
| `presentation/SPEAKER_SCRIPT.md` | The spoken text per slide, with objectives, timings, pronunciation notes and anticipated questions |
| `presentation/audio/Smart_Factory_AI_Full_Narration.mp3` | Complete recorded narration (11:18.7, 1,511 words) |
| `presentation/audio/slides/Slide_01..13.mp3` | The same narration split per slide, for rehearsal |
| `presentation/audio/narration_manifest.json` | Voice, settings, per-slide word counts, durations and SHA-256 hashes |
| `presentation/assets/charts/` | The six result charts used by the deck |
| `presentation/assets/photography/` | The three photographs used by the deck |

Every figure in the deck comes from `results/`; the numbers in the narration are
the values in this README and in the technical documentation (accuracy 0.9760,
recall 0.4510, 28 of 51 missed, threshold 0.33, LSTM MAE 0.5226 °C, 756 common
targets).

The build scripts that generated the deck, the PDF export, the design blueprint
and the claim-verification and audit utilities were removed in the last
repository cleanup. The deck, its script and its audio are kept as final
deliverables; they are not regenerable from this repository as it stands. A PDF
export is not present in the tree — export it from the PPTX if you need one.

## 24. Dependencies and technologies

| Layer | Technology |
|---|---|
| Language | Python 3.14.3 |
| Deep learning | TensorFlow 2.22.0 / Keras 3.16.0 |
| Classical ML, metrics, splitting | scikit-learn 1.9.1 |
| Resampling | imbalanced-learn 0.14.2 |
| Data | pandas 3.1.2, NumPy 2.5.5 |
| Configuration | PyYAML (`config.yaml`) |
| Figures | matplotlib, seaborn |
| Persistence | Keras `.keras`, joblib, JSON / CSV |
| Notebooks | nbformat, nbconvert, Jupyter kernel |
| Tests | pytest |
| Presentation | PowerPoint (PPTX), MP3 narration |

TensorFlow and Keras are runtime requirements of `src/ann`, `src/rnn` and the
pipelines; the data, preprocessing and plotting modules import them only when
needed.

## 25. Scientific limitations

- **Single seed (42).** Deterministic within a seed; no across-seed confidence
  intervals, so small metric differences may be noise.
- **ANN recall is the weak point.** 28 of 51 test failures are missed; accuracy
  0.9760 is dominated by the class balance.
- **No cost-weighted threshold, no calibration analysis, no failure-mode
  breakdown.** F1 treats a false alarm and a missed failure as equally costly,
  which a factory does not.
- **The RNN series is synthetic** — stationary Gaussian noise, no drift, gaps or
  regime changes, so its MAE does not transfer to real sensor data.
- **The naive baseline is strong**, which makes the networks' absolute gains
  modest (LSTM ≈ 28 % better in relative terms).
- **The common-target analysis drops the 96 earliest test targets** to keep
  chronology intact.
- **The model is not industrially deployable.**

Full discussion: [`docs/LIMITATIONS_AND_FUTURE_WORK.md`](docs/LIMITATIONS_AND_FUTURE_WORK.md).

## 26. References

- Matzka, S. (2020). *AI4I 2020 Predictive Maintenance Dataset* [Data set].
  UCI Machine Learning Repository. <https://doi.org/10.24432/C5HS5C>
- Hochreiter, S., & Schmidhuber, J. (1997). Long Short-Term Memory.
  *Neural Computation*, 9(8), 1735–1780.
- Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986). Learning
  representations by back-propagating errors. *Nature*, 323, 533–536.
- Kingma, D. P., & Ba, J. (2015). Adam: A Method for Stochastic Optimization.
  *ICLR*.
- Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python.
  *JMLR*, 12, 2825–2830.
- Abadi, M. et al. (2016). TensorFlow: A System for Large-Scale Machine
  Learning. *OSDI*.
- Lemaître, G., Nogueira, F., & Aridas, C. K. (2017). Imbalanced-learn: A Python
  Toolbox to Tackle the Curse of Imbalanced Datasets in Machine Learning.
  *JMLR*, 18(17), 1–5.
- Assignment specification: `Projet_IA_Sujet (2).pdf` (in this repository).

## 27. Documentation index

| Document | Purpose |
|---|---|
| [`docs/TECHNICAL_DOCUMENTATION.md`](docs/TECHNICAL_DOCUMENTATION.md) | Canonical implementation reference: datasets, schemas, preprocessing, methodology, generated result tables, artifact provenance, reproduction |
| [`docs/ACADEMIC_REQUIREMENTS_COMPLIANCE.md`](docs/ACADEMIC_REQUIREMENTS_COMPLIANCE.md) | Requirement-by-requirement matrix against the assignment, with evidence and status |
| [`docs/LIMITATIONS_AND_FUTURE_WORK.md`](docs/LIMITATIONS_AND_FUTURE_WORK.md) | Honest limitations and justified next steps |
| [`presentation/SPEAKER_SCRIPT.md`](presentation/SPEAKER_SCRIPT.md) | The presentation narration per slide |
